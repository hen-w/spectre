// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"

#include <pup.h>
#include <pup_stl.h>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Trace.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/ATilde.hpp"
#include "Evolution/Systems/Ccz4/Christoffel.hpp"
#include "Evolution/Systems/Ccz4/FiniteDifference/System.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace Ccz4::Solutions {
template <typename SolutionType>
Ccz4WrappedGr<SolutionType>::Ccz4WrappedGr(const SolutionType& wrapped_solution)
    : SolutionType(wrapped_solution) {}

template <typename SolutionType>
Ccz4WrappedGr<SolutionType>::Ccz4WrappedGr(CkMigrateMessage* msg)
    : InitialData(msg), SolutionType(msg) {}

template <typename SolutionType>
std::unique_ptr<evolution::initial_data::InitialData>
Ccz4WrappedGr<SolutionType>::get_clone() const {
  return std::make_unique<Ccz4WrappedGr<SolutionType>>(*this);
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::ConformalMetric<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::ConformalMetric<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& spatial_metric = get<gr::Tags::SpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  Scalar<DataVector> conformal_factor;
  get(conformal_factor) = pow(get(sqrt_det_spatial_metric), -1. / 3.);
  tnsr::ii<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      conformal_spatial_metric;
  ::tenex::evaluate<ti::i, ti::j>(make_not_null(&conformal_spatial_metric),
                                  (conformal_factor)() * (conformal_factor)() *
                                      (spatial_metric)(ti::i, ti::j));
  return {std::move(conformal_spatial_metric)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::ConformalFactor<DataVector>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::ConformalFactor<DataVector>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  Scalar<DataVector> conformal_factor;
  get(conformal_factor) = pow(get(sqrt_det_spatial_metric), -1. / 3.);

  return {std::move(conformal_factor)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::ATilde<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::ATilde<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& spatial_metric = get<gr::Tags::SpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  Scalar<DataVector> conformal_factor_squared;
  get(conformal_factor_squared) = pow(get(sqrt_det_spatial_metric), -2. / 3.);
  const auto& extrinsic_curvature = get<gr::Tags::ExtrinsicCurvature<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto trace_extrinsic_curvature =
      trace(extrinsic_curvature, inverse_spatial_metric);

  return {::Ccz4::a_tilde(conformal_factor_squared, spatial_metric,
                          extrinsic_curvature, trace_extrinsic_curvature)};
}

template <typename SolutionType>
tuples::TaggedTuple<gr::Tags::TraceExtrinsicCurvature<DataVector>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<gr::Tags::TraceExtrinsicCurvature<DataVector>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& extrinsic_curvature = get<gr::Tags::ExtrinsicCurvature<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto trace_extrinsic_curvature =
      trace(extrinsic_curvature, inverse_spatial_metric);

  return {std::move(trace_extrinsic_curvature)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::Theta<DataVector>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::Theta<DataVector>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  // Theta won't be exactly zero due to numerical errors
  // in the initial data leading to constraint violations.
  // But in practice evolutions set this to zero; see e.g.
  // Dumbser2017okk
  const auto theta =
      make_with_value<Scalar<DataVector>>(sqrt_det_spatial_metric, 0.0);

  return {std::move(theta)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::GammaHat<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::GammaHat<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  Scalar<DataVector> inverse_conformal_factor_squared;
  get(inverse_conformal_factor_squared) =
      pow(get(sqrt_det_spatial_metric), 2. / 3.);
  const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  tnsr::II<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      inverse_conformal_spatial_metric;
  ::tenex::evaluate<ti::I, ti::J>(
      make_not_null(&inverse_conformal_spatial_metric),
      inverse_conformal_factor_squared() *
          inverse_spatial_metric(ti::I, ti::J));

  const auto& d_spatial_metric = get<DerivSpatialMetric>(intermediate_vars);
  tnsr::i<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      d_det_spatial_metric;
  ::tenex::evaluate<ti::i>(make_not_null(&d_det_spatial_metric),
                           sqrt_det_spatial_metric() *
                               sqrt_det_spatial_metric() *
                               inverse_spatial_metric(ti::J, ti::K) *
                               d_spatial_metric(ti::i, ti::j, ti::k));
  const auto& spatial_metric = get<gr::Tags::SpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  tnsr::ijj<DataVector,
            Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      field_d(get(inverse_conformal_factor_squared));
  for (size_t k = 0;
       k < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; k++) {
    for (size_t i = 0;
         i < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; i++) {
      for (size_t j = i;
           j < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; j++) {
        field_d.get(k, i, j) = d_spatial_metric.get(k, i, j) /
                                   get(inverse_conformal_factor_squared) -
                               pow(get(inverse_conformal_factor_squared), -4) *
                                   d_det_spatial_metric.get(k) *
                                   spatial_metric.get(i, j) / 3.;
        field_d.get(k, i, j) *= 0.5;
      }
    }
  }

  const auto conformal_christoffel_second_kind =
      ::Ccz4::conformal_christoffel_second_kind(
          inverse_conformal_spatial_metric, field_d);
  // \tilde{Gamma}^i in Ccz4
  const auto contracted_conformal_christoffel_second_kind =
      ::Ccz4::contracted_conformal_christoffel_second_kind(
          inverse_conformal_spatial_metric, conformal_christoffel_second_kind);

  // Similar to Theta, we assume the spatial Z4 constraints are zero,
  // so \hat{Gamma}^i = \tilde{Gamma}^i
  return {std::move(contracted_conformal_christoffel_second_kind)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::AuxiliaryShiftB<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::AuxiliaryShiftB<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  const double one_over_f = 1. / ::Ccz4::fd::System::f;
  const bool shifting_shift = ::Ccz4::fd::System::shifting_shift;

  tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      auxiliary_shift_b;
  const auto& shift = get<gr::Tags::Shift<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& d_shift = get<DerivShift>(intermediate_vars);
  const auto& dt_shift = get<::Tags::dt<gr::Tags::Shift<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>>(
      intermediate_vars);

  if (shifting_shift) {
    ::tenex::evaluate<ti::I>(
        make_not_null(&auxiliary_shift_b),
        one_over_f * dt_shift(ti::I) -
            one_over_f * shift(ti::K) * d_shift(ti::k, ti::I));
  } else {
    ::tenex::evaluate<ti::I>(make_not_null(&auxiliary_shift_b),
                             one_over_f * dt_shift(ti::I));
  }

  return {std::move(auxiliary_shift_b)};
}

template <typename SolutionType>
tuples::TaggedTuple<::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector,
    Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
    tmpl::size_t<Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
    Frame::Inertial>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
        tmpl::size_t<Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
        Frame::Inertial>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
    const auto& sqrt_det_spatial_metric =
        get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
    const auto& d_spatial_metric = get<DerivSpatialMetric>(intermediate_vars);
    Scalar<DataVector> conformal_factor;
    get(conformal_factor) = pow(get(sqrt_det_spatial_metric), -1. / 3.);
    const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
        intermediate_vars);
    tnsr::i<DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
        d_conformal_factor;
    ::tenex::evaluate<ti::i>(
        make_not_null(&d_conformal_factor),
        -1. / 6. * conformal_factor() * inverse_spatial_metric(ti::M, ti::L)
            * d_spatial_metric(ti::i, ti::m, ti::l));

    const auto& spatial_metric = get<gr::Tags::SpatialMetric<
        DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
        intermediate_vars);
    tnsr::ijj<DataVector,
              Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
        d_conformal_spatial_metric;
    ::tenex::evaluate<ti::i, ti::j, ti::k>(
        make_not_null(&d_conformal_spatial_metric),
        conformal_factor() * conformal_factor()
            * d_spatial_metric(ti::i, ti::j, ti::k) +
        2. * conformal_factor() * d_conformal_factor(ti::i)
            * spatial_metric(ti::j, ti::k));
    return {std::move(d_conformal_spatial_metric)};
}

template <typename SolutionType>
tuples::TaggedTuple<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
    tmpl::size_t<Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
    Frame::Inertial>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
        tmpl::size_t<Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>,
        Frame::Inertial>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
    const auto& sqrt_det_spatial_metric =
        get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
    const auto& d_spatial_metric = get<DerivSpatialMetric>(intermediate_vars);
    Scalar<DataVector> conformal_factor;
    get(conformal_factor) = pow(get(sqrt_det_spatial_metric), -1. / 3.);
    const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
        DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
        intermediate_vars);
    tnsr::i<DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
        d_conformal_factor;
    ::tenex::evaluate<ti::i>(
        make_not_null(&d_conformal_factor),
        -1. / 6. * conformal_factor() * inverse_spatial_metric(ti::M, ti::L)
            * d_spatial_metric(ti::i, ti::m, ti::l));
    return {std::move(d_conformal_factor)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::FieldA<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::FieldA<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  // FieldA_i = d_i(ln alpha) = d_i(alpha) / alpha
  const auto& lapse =
      get<gr::Tags::Lapse<DataVector>>(intermediate_vars);
  const auto& d_lapse = get<DerivLapse>(intermediate_vars);
  tnsr::i<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      field_a;
  for (size_t i = 0;
       i < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; i++) {
    field_a.get(i) = d_lapse.get(i) / get(lapse);
  }
  return {std::move(field_a)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::FieldB<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::FieldB<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  // FieldB_{iJ} = d_i(beta^J)
  const auto& d_shift = get<DerivShift>(intermediate_vars);
  tnsr::iJ<DataVector,
            Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      field_b;
  for (size_t i = 0;
       i < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; i++) {
    for (size_t j = 0;
         j < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; j++) {
      field_b.get(i, j) = d_shift.get(i, j);
    }
  }
  return {std::move(field_b)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::FieldD<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::FieldD<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  // FieldD_{ijk} = 0.5 * d_i(conformal_metric_{jk})
  // Reuse the same computation as the GammaHat overload
  const auto& sqrt_det_spatial_metric =
      get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(intermediate_vars);
  Scalar<DataVector> inverse_conformal_factor_squared;
  get(inverse_conformal_factor_squared) =
      pow(get(sqrt_det_spatial_metric), 2. / 3.);
  const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
      DataVector,
      Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  const auto& d_spatial_metric = get<DerivSpatialMetric>(intermediate_vars);
  tnsr::i<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      d_det_spatial_metric;
  ::tenex::evaluate<ti::i>(make_not_null(&d_det_spatial_metric),
                           sqrt_det_spatial_metric() *
                               sqrt_det_spatial_metric() *
                               inverse_spatial_metric(ti::J, ti::K) *
                               d_spatial_metric(ti::i, ti::j, ti::k));
  const auto& spatial_metric = get<gr::Tags::SpatialMetric<
      DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  tnsr::ijj<DataVector,
            Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      field_d(get(inverse_conformal_factor_squared));
  for (size_t k = 0;
       k < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; k++) {
    for (size_t i = 0;
         i < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; i++) {
      for (size_t j = i;
           j < Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim; j++) {
        field_d.get(k, i, j) = d_spatial_metric.get(k, i, j) /
                                   get(inverse_conformal_factor_squared) -
                               pow(get(inverse_conformal_factor_squared), -4) *
                                   d_det_spatial_metric.get(k) *
                                   spatial_metric.get(i, j) / 3.;
        field_d.get(k, i, j) *= 0.5;
      }
    }
  }
  return {std::move(field_d)};
}

template <typename SolutionType>
tuples::TaggedTuple<Ccz4::Tags::FieldP<
    DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>
Ccz4WrappedGr<SolutionType>::variables(
    const tnsr::I<DataVector, Ccz4::Solutions::Ccz4WrappedGr<
                                  SolutionType>::volume_dim>& /*x*/,
    tmpl::list<Ccz4::Tags::FieldP<
        DataVector,
        Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>> /*meta*/,
    const IntermediateVars& intermediate_vars) const {
  // FieldP_i = d_i(ln phi) = d_i(phi) / phi
  const auto& d_spatial_metric = get<DerivSpatialMetric>(intermediate_vars);
  const auto& inverse_spatial_metric = get<gr::Tags::InverseSpatialMetric<
      DataVector,
      Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>>(
      intermediate_vars);
  // d_i(ln phi) = d_i(phi)/phi = -1/6 * gamma^{ml} * d_i(gamma_{ml})
  tnsr::i<DataVector, Ccz4::Solutions::Ccz4WrappedGr<SolutionType>::volume_dim>
      field_p;
  ::tenex::evaluate<ti::i>(
      make_not_null(&field_p),
      -1. / 6. * inverse_spatial_metric(ti::M, ti::L) *
          d_spatial_metric(ti::i, ti::m, ti::l));
  return {std::move(field_p)};
}

template <typename SolutionType>
void Ccz4WrappedGr<SolutionType>::pup(PUP::er& p) {
  InitialData::pup(p);
  SolutionType::pup(p);
  // Only serialized where it can differ from the default, which keeps the
  // serialization of the other wrapped solutions unchanged
  if constexpr (has_initial_gauge_option) {
    p | initial_gauge_;
  }
}

template <typename SolutionType>
PUP::able::PUP_ID Ccz4WrappedGr<SolutionType>::my_PUP_ID = 0;

template <typename SolutionType>
bool operator==(const Ccz4WrappedGr<SolutionType>& lhs,
                const Ccz4WrappedGr<SolutionType>& rhs) {
  return static_cast<const SolutionType&>(lhs) ==
             static_cast<const SolutionType&>(rhs) and
         lhs.initial_gauge() == rhs.initial_gauge();
}

template <typename SolutionType>
bool operator!=(const Ccz4WrappedGr<SolutionType>& lhs,
                const Ccz4WrappedGr<SolutionType>& rhs) {
  return not(lhs == rhs);
}

#define CCZ4_WRAPPED_GR_SOLUTION_TYPE(data) BOOST_PP_TUPLE_ELEM(0, data)

#define CCZ4_WRAPPED_GR_INSTANTIATE(_, data)                                   \
  template class Ccz4::Solutions::Ccz4WrappedGr<CCZ4_WRAPPED_GR_SOLUTION_TYPE( \
      data)>;                                                                  \
  template bool Ccz4::Solutions::operator==(                                   \
      const Ccz4WrappedGr<CCZ4_WRAPPED_GR_SOLUTION_TYPE(data)>& lhs,           \
      const Ccz4WrappedGr<CCZ4_WRAPPED_GR_SOLUTION_TYPE(data)>& rhs);          \
  template bool Ccz4::Solutions::operator!=(                                   \
      const Ccz4WrappedGr<CCZ4_WRAPPED_GR_SOLUTION_TYPE(data)>& lhs,           \
      const Ccz4WrappedGr<CCZ4_WRAPPED_GR_SOLUTION_TYPE(data)>& rhs);
}  // namespace Ccz4::Solutions
