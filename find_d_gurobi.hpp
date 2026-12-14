#pragma once

#include <NTL/mat_GF2.h>
#include "gurobi_c++.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

struct GurobiDistanceResult {
    long lower_bound = 1;
    long upper_bound = -1;
    bool proven_optimal = false;
    int status = 0; // GRB_OPTIMAL, GRB_TIME_LIMIT, etc.
    double runtime_seconds = 0;
    NTL::vec_GF2 witness; // a nontrivial logical operator (row-vector storage)
};

namespace qec_gurobi_detail {

// Representatives of a basis for span(candidates)/rowspace(base).
// The caller guarantees that rowspace(base) is contained in span(candidates).
inline NTL::mat_GF2 quotient_rows(const NTL::mat_GF2& base,
                                  const NTL::mat_GF2& candidates)
{
    NTL::mat_GF2 span, result;
    NTL::image(span, base);
    result.SetDims(0, base.NumCols());
    for (long i = 0; i < candidates.NumRows(); ++i) {
        const long rank = span.NumRows();
        NTL::mat_GF2 extended(span);
        extended.SetDims(rank + 1, base.NumCols());
        extended[rank] = candidates[i];
        const long new_rank = NTL::gauss(extended);
        if (new_rank > rank) {
            const long count = result.NumRows();
            result.SetDims(count + 1, base.NumCols());
            result[count] = candidates[i];
            extended.SetDims(new_rank, base.NumCols());
            span = extended;
        }
    }
    return result;
}

} // namespace qec_gurobi_detail

// IMPORTANT: pass H_X and H_Z, NOT logical_basis and stabilizer_basis.
// Finds d_Z = min wt(z) for z in ker(H_X) outside rowspace(H_Z).
// Swap hx and hz to find d_X. The CSS distance is min(d_X,d_Z).
// All arithmetic used to construct/verify logical operators is over GF(2).
// The MILP uses sparse parity checks, integer parity variables, and binary bits.
// No 64-bit enumeration limit. A time limit returns bounds, not an exact distance.
inline GurobiDistanceResult find_d_gurobi(
    const NTL::mat_GF2& hx,
    const NTL::mat_GF2& hz,
    int threads = 32,
    double time_limit_seconds = 7200,
    bool show_progress = true,
    const std::string& log_file = "gurobi_distance.log")
{
    if (hx.NumCols() != hz.NumCols())
        throw std::invalid_argument("Hx and Hz must have equal column counts");
    if (threads < 0 || !std::isfinite(time_limit_seconds) || time_limit_seconds < 0)
        throw std::invalid_argument("Threads and time limit must be nonnegative");
    if (!NTL::IsZero(hx * NTL::transpose(hz)))
        throw std::invalid_argument("CSS checks must satisfy Hx * transpose(Hz) = 0");

    const long n = hx.NumCols();

    // NTL kernel returns a LEFT kernel with basis vectors as rows.
    // Transposing the argument produces row vectors in the desired right kernel.
    NTL::mat_GF2 kernel_z, kernel_x;
    NTL::kernel(kernel_z, NTL::transpose(hx));
    NTL::kernel(kernel_x, NTL::transpose(hz));
    const auto logical_z = qec_gurobi_detail::quotient_rows(hz, kernel_z);
    const auto detectors = qec_gurobi_detail::quotient_rows(hx, kernel_x);
    const long k = detectors.NumRows();
    if (k == 0)
        throw std::invalid_argument("No nontrivial logical operators");
    if (logical_z.NumRows() != k)
        throw std::runtime_error("Inconsistent CSS logical dimensions");

    // At least one detector has odd overlap precisely when a kernel vector
    // represents a nontrivial logical class.
    long start_row = 0;
    for (long i = 1; i < k; ++i)
        if (NTL::weight(logical_z[i]) < NTL::weight(logical_z[start_row]))
            start_row = i;

    GurobiDistanceResult result;
    result.witness = logical_z[start_row];
    result.upper_bound = NTL::weight(result.witness);

    GRBEnv env(true);
    env.set(GRB_IntParam_OutputFlag, show_progress ? 1 : 0);
    env.start(); // Requires a valid Gurobi license.
    GRBModel model(env);
    model.set(GRB_StringAttr_ModelName, "binary_logical_distance");
    model.set(GRB_IntParam_Threads, threads);
    model.set(GRB_DoubleParam_TimeLimit, time_limit_seconds);
    model.set(GRB_DoubleParam_MIPGap, 0.0);
    model.set(GRB_DoubleParam_MIPGapAbs, 0.0);
    if (!log_file.empty())
        model.set(GRB_StringParam_LogFile, log_file);

    std::vector<GRBVar> z;
    z.reserve(n);
    GRBLinExpr objective = 0;
    for (long j = 0; j < n; ++j) {
        z.push_back(model.addVar(0, 1, 0, GRB_BINARY, "z_" + std::to_string(j)));
        z.back().set(GRB_DoubleAttr_Start, NTL::IsOne(result.witness[j]) ? 1.0 : 0.0);
        objective += z.back();
    }

    // Ordinary integer equality: sum_j Hx[i][j]*z[j] = 2*q[i].
    for (long i = 0; i < hx.NumRows(); ++i) {
        GRBLinExpr sum = 0;
        long degree = 0, start_sum = 0;
        for (long j = 0; j < n; ++j) {
            if (NTL::IsOne(hx[i][j])) {
                sum += z[j];
                ++degree;
                if (NTL::IsOne(result.witness[j])) ++start_sum;
            }
        }
        GRBVar q = model.addVar(0, degree / 2, 0, GRB_INTEGER,
                                "check_parity_" + std::to_string(i));
        q.set(GRB_DoubleAttr_Start, start_sum / 2);
        model.addConstr(sum == 2 * q, "check_" + std::to_string(i));
    }

    // sum_j detectors[i][j]*z[j] = 2*t[i] + odd[i].
    GRBLinExpr nontrivial = 0;
    for (long i = 0; i < k; ++i) {
        GRBLinExpr sum = 0;
        long degree = 0, start_sum = 0;
        for (long j = 0; j < n; ++j) {
            if (NTL::IsOne(detectors[i][j])) {
                sum += z[j];
                ++degree;
                if (NTL::IsOne(result.witness[j])) ++start_sum;
            }
        }
        GRBVar odd = model.addVar(0, 1, 0, GRB_BINARY,
                                  "logical_odd_" + std::to_string(i));
        GRBVar t = model.addVar(0, degree / 2, 0, GRB_INTEGER,
                                "logical_parity_" + std::to_string(i));
        odd.set(GRB_DoubleAttr_Start, start_sum % 2);
        t.set(GRB_DoubleAttr_Start, start_sum / 2);
        nontrivial += odd;
        model.addConstr(sum == 2 * t + odd, "logical_" + std::to_string(i));
    }
    model.addConstr(nontrivial >= 1, "nontrivial_logical_class");
    model.addConstr(objective >= 1, "nonzero_weight");
    model.setObjective(objective, GRB_MINIMIZE);
    model.optimize();

    result.status = model.get(GRB_IntAttr_Status);
    result.runtime_seconds = model.get(GRB_DoubleAttr_Runtime);
    if (result.status == GRB_INFEASIBLE || result.status == GRB_INF_OR_UNBD ||
        result.status == GRB_UNBOUNDED)
        throw std::runtime_error("Unexpected infeasible/unbounded distance model");

    if (model.get(GRB_IntAttr_SolCount) > 0) {
        NTL::vec_GF2 candidate;
        candidate.SetLength(n);
        for (long j = 0; j < n; ++j)
            candidate[j] = z[j].get(GRB_DoubleAttr_X) > 0.5 ? 1 : 0;
        const long weight = NTL::weight(candidate);
        if (!NTL::IsZero(hx * candidate) || NTL::IsZero(detectors * candidate) ||
            weight != std::llround(model.get(GRB_DoubleAttr_ObjVal)))
            throw std::runtime_error("Solver witness failed exact GF(2) verification");
        if (weight <= result.upper_bound) {
            result.upper_bound = weight;
            result.witness = candidate;
        }
    }

    const double bound = model.get(GRB_DoubleAttr_ObjBound);
    if (std::isfinite(bound) && bound >= 1 && bound <= n)
        result.lower_bound = std::max(1L, static_cast<long>(std::ceil(bound - 1e-6)));
    result.proven_optimal = result.status == GRB_OPTIMAL;
    if (result.proven_optimal)
        result.lower_bound = result.upper_bound;
    if (result.lower_bound > result.upper_bound)
        throw std::runtime_error("Inconsistent solver bounds");
    return result;
}
