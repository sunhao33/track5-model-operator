/*
 * ComplexMatmul2d — torch.extension (C++/ATen) kernel for FNO SpectralConv2d.
 *
 * Implements the frequency-domain complex matrix multiplication:
 *   out_{b,o,m,n} = sum_i x_{b,i,m,n} * w_{i,o,m,n}
 *
 * This is the C++ extension counterpart to the Python
 * ComplexMatmul2dFunction(torch.autograd.Function).
 *
 * Build:
 *   cd track5/spectral_conv2d/cpp
 *   python setup.py install
 *
 * Or compile on-the-fly:
 *   import torch.utils.cpp_extension
 *   complex_matmul = torch.utils.cpp_extension.load(
 *       name='complex_matmul', sources=['cpp/complex_matmul.cpp'])
 *
 * SUPA Mapping (BIREN GPU):
 *   The broadcast-mul + reduce_sum pattern in forward/backward maps
 *   directly to SUPA element-wise mul / reduce_sum / fused_madd primitives.
 *   On BIREN hardware, replace ATen ops with their SUPA equivalents.
 */

#include <torch/extension.h>
#include <vector>


// ============================================================
//  Standalone functions — callable from Python for testing
// ============================================================

/*
 * 2D forward: out_{b,o,n,m} = sum_i x_{b,i,n,m} * w_{i,o,n,m}
 *
 * Shapes:
 *   x_real, x_imag: (B, C_in,  M1, M2)
 *   w_real, w_imag: (C_in, C_out, M1, M2)
 *   returns:        (B, C_out, M1, M2) real, (B, C_out, M1, M2) imag
 *
 * SUPA equivalent: supa.elementwise_mul + supa.reduce_sum + supa.fused_madd
 */
std::vector<torch::Tensor> complex_matmul_2d_forward(
    torch::Tensor x_real,
    torch::Tensor x_imag,
    torch::Tensor w_real,
    torch::Tensor w_imag
) {
    // Align contraction dim: w -> (1, C_out, C_in, M1, M2), x -> (B, 1, C_in, M1, M2)
    auto wr_t = w_real.permute({1, 0, 2, 3}).unsqueeze(0);
    auto wi_t = w_imag.permute({1, 0, 2, 3}).unsqueeze(0);

    // (a+bi)(c+di) = (ac-bd) + (ad+bc)i
    auto ac = (x_real.unsqueeze(1) * wr_t).sum(2);   // → supa.elementwise_mul + supa.reduce_sum
    auto bd = (x_imag.unsqueeze(1) * wi_t).sum(2);
    auto ad = (x_real.unsqueeze(1) * wi_t).sum(2);
    auto bc = (x_imag.unsqueeze(1) * wr_t).sum(2);

    auto out_real = ac - bd;   // → supa.fused_madd(ac, -1, bd)
    auto out_imag = ad + bc;   // → supa.fused_madd(ad, +1, bc)

    return {out_real, out_imag};
}


/*
 * 2D backward for x: dL/dx = dL/dout * conj(W)
 *
 * Contract over C_out (dim=1).
 * Shapes:
 *   grad_out_real, grad_out_imag: (B, C_out, M1, M2)
 *   w_real, w_imag:               (C_in, C_out, M1, M2)
 *   returns:                      (B, C_in, M1, M2) real, imag
 */
std::vector<torch::Tensor> complex_matmul_2d_backward_x(
    torch::Tensor grad_out_real,
    torch::Tensor grad_out_imag,
    torch::Tensor w_real,
    torch::Tensor w_imag
) {
    auto wr_t = w_real.permute({1, 0, 2, 3}).unsqueeze(0);  // (1, C_out, C_in, M1, M2)
    auto wi_t = w_imag.permute({1, 0, 2, 3}).unsqueeze(0);

    // dL/dx = dL/dout * conj(W): real = gor*wr + goi*wi, imag = goi*wr - gor*wi
    auto dx_real = (grad_out_real.unsqueeze(2) * wr_t).sum(1) +
                   (grad_out_imag.unsqueeze(2) * wi_t).sum(1);
    auto dx_imag = (grad_out_imag.unsqueeze(2) * wr_t).sum(1) -
                   (grad_out_real.unsqueeze(2) * wi_t).sum(1);

    return {dx_real, dx_imag};
}


/*
 * 2D backward for w: dL/dw = conj(X) * dL/dout
 *
 * Contract over B (dim=0).
 * Shapes:
 *   x_real, x_imag:              (B, C_in,  M1, M2)
 *   grad_out_real, grad_out_imag:(B, C_out, M1, M2)
 *   returns:                     (C_in, C_out, M1, M2) real, imag
 */
std::vector<torch::Tensor> complex_matmul_2d_backward_w(
    torch::Tensor x_real,
    torch::Tensor x_imag,
    torch::Tensor grad_out_real,
    torch::Tensor grad_out_imag
) {
    // dL/dw = conj(X) * dL/dout: real = xr*gor + xi*goi, imag = xr*goi - xi*gor
    auto dw_real = (x_real.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(0) +
                   (x_imag.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(0);
    auto dw_imag = (x_real.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(0) -
                   (x_imag.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(0);

    return {dw_real, dw_imag};
}


// ============================================================
//  3D versions — extra spatial dimension p
// ============================================================

std::vector<torch::Tensor> complex_matmul_3d_forward(
    torch::Tensor x_real,    // (B, C_in,  M1, M2, M3)
    torch::Tensor x_imag,
    torch::Tensor w_real,    // (C_in, C_out, M1, M2, M3)
    torch::Tensor w_imag
) {
    auto wr_t = w_real.permute({1, 0, 2, 3, 4}).unsqueeze(0);
    auto wi_t = w_imag.permute({1, 0, 2, 3, 4}).unsqueeze(0);

    auto ac = (x_real.unsqueeze(1) * wr_t).sum(2);
    auto bd = (x_imag.unsqueeze(1) * wi_t).sum(2);
    auto ad = (x_real.unsqueeze(1) * wi_t).sum(2);
    auto bc = (x_imag.unsqueeze(1) * wr_t).sum(2);

    return {ac - bd, ad + bc};
}


std::vector<torch::Tensor> complex_matmul_3d_backward_x(
    torch::Tensor grad_out_real,  // (B, C_out, M1, M2, M3)
    torch::Tensor grad_out_imag,
    torch::Tensor w_real,         // (C_in, C_out, M1, M2, M3)
    torch::Tensor w_imag
) {
    auto wr_t = w_real.permute({1, 0, 2, 3, 4}).unsqueeze(0);
    auto wi_t = w_imag.permute({1, 0, 2, 3, 4}).unsqueeze(0);

    auto dx_real = (grad_out_real.unsqueeze(2) * wr_t).sum(1) +
                   (grad_out_imag.unsqueeze(2) * wi_t).sum(1);
    auto dx_imag = (grad_out_imag.unsqueeze(2) * wr_t).sum(1) -
                   (grad_out_real.unsqueeze(2) * wi_t).sum(1);

    return {dx_real, dx_imag};
}


std::vector<torch::Tensor> complex_matmul_3d_backward_w(
    torch::Tensor x_real,         // (B, C_in, M1, M2, M3)
    torch::Tensor x_imag,
    torch::Tensor grad_out_real,  // (B, C_out, M1, M2, M3)
    torch::Tensor grad_out_imag
) {
    auto dw_real = (x_real.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(0) +
                   (x_imag.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(0);
    auto dw_imag = (x_real.unsqueeze(2) * grad_out_imag.unsqueeze(1)).sum(0) -
                   (x_imag.unsqueeze(2) * grad_out_real.unsqueeze(1)).sum(0);

    return {dw_real, dw_imag};
}


// ============================================================
//  torch::autograd::Function — full autograd integration
// ============================================================

class ComplexMatmul2dCpp : public torch::autograd::Function<ComplexMatmul2dCpp> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        torch::Tensor x_real, torch::Tensor x_imag,
        torch::Tensor w_real, torch::Tensor w_imag
    ) {
        ctx->save_for_backward({x_real, x_imag, w_real, w_imag});

        auto wr_t = w_real.permute({1, 0, 2, 3}).unsqueeze(0);
        auto wi_t = w_imag.permute({1, 0, 2, 3}).unsqueeze(0);

        auto ac = (x_real.unsqueeze(1) * wr_t).sum(2);
        auto bd = (x_imag.unsqueeze(1) * wi_t).sum(2);
        auto ad = (x_real.unsqueeze(1) * wi_t).sum(2);
        auto bc = (x_imag.unsqueeze(1) * wr_t).sum(2);

        return {ac - bd, ad + bc};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto x_real = saved[0], x_imag = saved[1];
        auto w_real = saved[2], w_imag = saved[3];
        auto gor = grad_outputs[0], goi = grad_outputs[1];

        auto wr_t = w_real.permute({1, 0, 2, 3}).unsqueeze(0);
        auto wi_t = w_imag.permute({1, 0, 2, 3}).unsqueeze(0);

        auto dxr = (gor.unsqueeze(2) * wr_t).sum(1) + (goi.unsqueeze(2) * wi_t).sum(1);
        auto dxi = (goi.unsqueeze(2) * wr_t).sum(1) - (gor.unsqueeze(2) * wi_t).sum(1);

        auto dwr = (x_real.unsqueeze(2) * gor.unsqueeze(1)).sum(0) +
                   (x_imag.unsqueeze(2) * goi.unsqueeze(1)).sum(0);
        auto dwi = (x_real.unsqueeze(2) * goi.unsqueeze(1)).sum(0) -
                   (x_imag.unsqueeze(2) * gor.unsqueeze(1)).sum(0);

        return {dxr, dxi, dwr, dwi};
    }
};


class ComplexMatmul3dCpp : public torch::autograd::Function<ComplexMatmul3dCpp> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        torch::Tensor x_real, torch::Tensor x_imag,
        torch::Tensor w_real, torch::Tensor w_imag
    ) {
        ctx->save_for_backward({x_real, x_imag, w_real, w_imag});

        auto wr_t = w_real.permute({1, 0, 2, 3, 4}).unsqueeze(0);
        auto wi_t = w_imag.permute({1, 0, 2, 3, 4}).unsqueeze(0);

        auto ac = (x_real.unsqueeze(1) * wr_t).sum(2);
        auto bd = (x_imag.unsqueeze(1) * wi_t).sum(2);
        auto ad = (x_real.unsqueeze(1) * wi_t).sum(2);
        auto bc = (x_imag.unsqueeze(1) * wr_t).sum(2);

        return {ac - bd, ad + bc};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto x_real = saved[0], x_imag = saved[1];
        auto w_real = saved[2], w_imag = saved[3];
        auto gor = grad_outputs[0], goi = grad_outputs[1];

        auto wr_t = w_real.permute({1, 0, 2, 3, 4}).unsqueeze(0);
        auto wi_t = w_imag.permute({1, 0, 2, 3, 4}).unsqueeze(0);

        auto dxr = (gor.unsqueeze(2) * wr_t).sum(1) + (goi.unsqueeze(2) * wi_t).sum(1);
        auto dxi = (goi.unsqueeze(2) * wr_t).sum(1) - (gor.unsqueeze(2) * wi_t).sum(1);

        auto dwr = (x_real.unsqueeze(2) * gor.unsqueeze(1)).sum(0) +
                   (x_imag.unsqueeze(2) * goi.unsqueeze(1)).sum(0);
        auto dwi = (x_real.unsqueeze(2) * goi.unsqueeze(1)).sum(0) -
                   (x_imag.unsqueeze(2) * gor.unsqueeze(1)).sum(0);

        return {dxr, dxi, dwr, dwi};
    }
};


// ============================================================
//  Module definition
// ============================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_2d",          &complex_matmul_2d_forward);
    m.def("backward_x_2d",       &complex_matmul_2d_backward_x);
    m.def("backward_w_2d",       &complex_matmul_2d_backward_w);
    m.def("forward_3d",          &complex_matmul_3d_forward);
    m.def("backward_x_3d",       &complex_matmul_3d_backward_x);
    m.def("backward_w_3d",       &complex_matmul_3d_backward_w);

    // torch::autograd::Function subclasses registered above
    // (ComplexMatmul2dCpp, ComplexMatmul3dCpp) are NOT bound via pybind11.
    // The Python wrapper (complex_matmul_wrapper.py) provides torch.autograd.Function
    // integration using the standalone forward_2d/backward_x_2d/etc. functions above.
}
