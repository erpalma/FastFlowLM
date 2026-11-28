// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_matmul.hpp
/// \brief the drafter's matrix products on the NPU: bfp16ebs8 weights x up to 8 token rows (OP_GEMMB of the verify
///        overlay, the native 8x8x8 mmul with the weights streamed once), see FLM_Xclbin/Inkling2/verify_layer
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "npu_utils/npu_utils.hpp"

namespace dflash2 {

class npu_matmul {
public:
    /// \brief a block of rows of a package matrix (uint8 [N][K/8][9], bfp16ebs8)
    struct part {
        const uint8_t* data;
        int N;
    };
    npu_matmul(npu_xclbin_manager* npu, const std::string& xclbin);
    ~npu_matmul();
    /// \brief a matrix of the parts' rows one after the other (all K columns); returns its id. Before commit()
    int add(const std::vector<part>& parts, int K);
    /// \brief lay the weights out for the cores and upload them; after the last add()
    void commit();
    /// \brief Y[t][0 .. N) = W X[t] (X [T][K] fp32, T <= 8), one run. Y rows are ldy apart
    void run(int id, const float* X, int T, float* Y, int ldy);
    /// \brief runs, wall seconds in them (all of run()), and the bytes of weights streamed
    double seconds() const;
    long long runs() const;
    double weight_bytes() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace dflash2
