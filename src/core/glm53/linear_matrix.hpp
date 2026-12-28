// The projections on the GPU's matrix units: which calls they take, and in which form. Plain C++, so a host test can
// ask the same questions.
//
// Rule: an output is one F32 sum over K in ascending groups of 16 on the matrix unit (m16n8k16), whatever the form.
// So a row's bits depend neither on the rows beside it nor on how many there are: a token gets the same bits in a
// prompt piece, in a short last piece and when writing. The forms differ in the rows a block takes, hence in time only.
// The bits are not those of core/glm53/linear.cu: a matrix unit adds in an order NVIDIA leaves open.
#pragma once
#include <climits>

namespace ragon::kernels::glm53::matrix {

constexpr int kStageK = 64;    // values of K one pipeline stage holds
constexpr int kFewRows = 16;   // rows of the few-row form's block: writing, draft checks, short last pieces
constexpr int kWideRows = 256;  // rows of the wide form's block: prompt pieces

// The calls the matrix units take: every shape of the model but the head's (it has its own call). An odd N or a K that
// is no multiple of 64 stays on the row kernel at every M, so the choice never depends on M.
constexpr bool takes(int N, int K) {
  constexpr int top = INT_MAX - kWideRows;
  return N > 0 && K > 0 && N <= top && K <= top && N % 2 == 0 && K % kStageK == 0;
}

}  // namespace ragon::kernels::glm53::matrix
