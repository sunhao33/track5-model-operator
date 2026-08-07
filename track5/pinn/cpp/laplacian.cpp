/*
 * LaplacianStencil2d — torch.extension (C++/ATen) kernel for PINN.
 *
 * Implements the 5-point central-difference Laplacian stencil on a
 * regular 2D grid:
 *   nabla^2 T[i,j] = (T[i+1,j] + T[i-1,j] + T[i,j+1] + T[i,j-1] - 4*T[i,j]) / h^2
 *
 * This is the C++ extension counterpart to the Python
 * LaplacianStencilFunction(torch.autograd.Function).
 *
 * Build:
 *   cd track5/pinn/cpp
 *   python setup.py install
 *
 * SUPA Mapping (BIREN GPU):
 *   The 5-point stencil maps to a 2D convolution with a fixed 3x3 kernel.
 *   On BIREN hardware, the conv2d + scale operation maps to SUPA
 *   convolution primitives or can be fused into a single kernel launch.
 */

#include <torch/extension.h>
#include <vector>


// ============================================================
//  Standalone function — callable from Python
// ============================================================

/*
 * Compute nabla^2 T on a regular n*n grid via 5-point stencil.
 *
 * Args:
 *   T: (n*n,) or (n*n, 1) — temperature field, row-major
 *   n: grid side length (n >= 3)
 * Returns:
 *   laplacian: (n*n, 1)
 *
 * The stencil uses zero-padding at boundaries (consistent with
 * zero Dirichlet BC at edges).
 */
torch::Tensor laplacian_stencil_2d(
    torch::Tensor T,
    int64_t n
) {
    // Reshape to (1, 1, n, n)
    auto T_grid = T.reshape({1, 1, n, n}).contiguous();

    // 5-point stencil kernel: [[0,1,0],[1,-4,1],[0,1,0]]
    auto kernel = torch::tensor(
        {{ {{0.0, 1.0, 0.0},
            {1.0, -4.0, 1.0},
            {0.0, 1.0, 0.0}} }},
        T.options()
    );

    double h = 1.0 / (static_cast<double>(n) - 1.0);
    double h2 = h * h;

    // conv2d with 1-pixel zero-padding
    auto lap_grid = torch::conv2d(T_grid, kernel, /*bias=*/torch::Tensor(),
                                   /*stride=*/1, /*padding=*/1);

    auto laplacian = lap_grid.reshape({n * n, 1}) / h2;
    return laplacian;
}


// ============================================================
//  torch::autograd::Function — full autograd integration
// ============================================================

class LaplacianStencil2dCpp : public torch::autograd::Function<LaplacianStencil2dCpp> {
public:
    static torch::autograd::variable_list forward(
        torch::autograd::AutogradContext* ctx,
        torch::Tensor T,
        int64_t n
    ) {
        auto T_grid = T.reshape({1, 1, n, n}).contiguous();

        auto kernel = torch::tensor(
            {{ {{0.0, 1.0, 0.0},
                {1.0, -4.0, 1.0},
                {0.0, 1.0, 0.0}} }},
            T.options()
        );

        double h = 1.0 / (static_cast<double>(n) - 1.0);
        double h2 = h * h;

        auto lap_grid = torch::conv2d(T_grid, kernel, /*bias=*/torch::Tensor(),
                                       /*stride=*/1, /*padding=*/1);

        ctx->save_for_backward({kernel});
        ctx->saved_data["h2"] = h2;
        ctx->saved_data["n"] = n;

        auto laplacian = lap_grid.reshape({n * n, 1}) / h2;
        return {laplacian};
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext* ctx,
        torch::autograd::variable_list grad_outputs
    ) {
        auto saved = ctx->get_saved_variables();
        auto kernel = saved[0];
        auto go = grad_outputs[0];
        auto n = ctx->saved_data["n"].toInt();
        auto h2 = ctx->saved_data["h2"].toDouble();

        auto go_grid = go.reshape({1, 1, n, n}).contiguous();

        // The Laplacian stencil is self-adjoint — same stencil on grad_output
        auto grad_T_grid = torch::conv2d(go_grid, kernel, /*bias=*/torch::Tensor(),
                                          /*stride=*/1, /*padding=*/1);

        auto grad_T = grad_T_grid.reshape({n * n, 1}) / h2;
        return {grad_T, torch::Tensor()};  // no grad for n
    }
};


// ============================================================
//  Module definition
// ============================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("laplacian_stencil_2d", &laplacian_stencil_2d,
          "5-point stencil Laplacian on regular n×n grid");
}
