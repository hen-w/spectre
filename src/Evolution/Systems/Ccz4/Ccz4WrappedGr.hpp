// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <iosfwd>
#include <memory>
#include <string>
#include <type_traits>

#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Evolution/Systems/Ccz4/Tags.hpp"
#include "Options/Context.hpp"
#include "Options/String.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
class DataVector;
namespace gr::Solutions {
class HighSpinKerrPuncture;
}  // namespace gr::Solutions
namespace PUP {
class er;
}  // namespace PUP
namespace Options {
class Option;
template <typename T>
struct create_from_yaml;
}  // namespace Options
/// \endcond

namespace Ccz4::Solutions {
/// Coupled initial lapse and shift for the CCZ4 Kerr puncture.
enum class InitialGauge { AbsAnalytic, PreCollapsed };

std::ostream& operator<<(std::ostream& os, InitialGauge initial_gauge);

/*!
 * \brief A wrapper for general-relativity analytic solutions that loads
 * the analytic solution and then adds a function that returns
 * any combination of the Ccz4 evolution variables.
 * Specifically, see `Ccz4::fd::System`.
 *
 * For the Kerr puncture, `InitialGauge: AbsAnalytic` uses the
 * absolute Killing lapse and analytic shift. Its logarithmic lapse gradient
 * is undefined exactly at the throat. `PreCollapsed` sets the lapse to the
 * CCZ4 conformal factor \f$(\det\gamma_{ij})^{-1/6}\f$ and sets the shift
 * and auxiliary shift to zero. Both choices preserve the initial spatial
 * metric and extrinsic curvature.
 */
template <typename SolutionType>
class Ccz4WrappedGr : public virtual evolution::initial_data::InitialData,
                      public SolutionType {
 public:
  /// Whether the wrapper takes the `InitialGauge` option
  static constexpr bool has_initial_gauge_option =
      std::is_same_v<SolutionType, gr::Solutions::HighSpinKerrPuncture>;

  using SolutionType::SolutionType;

  // A template so that the explicit instantiations of the other wrapped
  // solutions do not instantiate it
  /// Construct the wrapped `gr::Solutions::HighSpinKerrPuncture` with the
  /// given initial gauge
  template <typename Solution = SolutionType>
  Ccz4WrappedGr(const double mass, const double dimensionless_spin,
                const Ccz4::Solutions::InitialGauge initial_gauge,
                const Options::Context& context = {})
    requires has_initial_gauge_option
      : SolutionType(mass, dimensionless_spin, context),
        initial_gauge_(initial_gauge) {}

  Ccz4WrappedGr() = default;
  Ccz4WrappedGr(const Ccz4WrappedGr& /*rhs*/) = default;
  Ccz4WrappedGr& operator=(const Ccz4WrappedGr& /*rhs*/) = default;
  Ccz4WrappedGr(Ccz4WrappedGr&& /*rhs*/) = default;
  Ccz4WrappedGr& operator=(Ccz4WrappedGr&& /*rhs*/) = default;
  ~Ccz4WrappedGr() override = default;

  explicit Ccz4WrappedGr(const SolutionType& wrapped_solution);

  auto get_clone() const
      -> std::unique_ptr<evolution::initial_data::InitialData> override;

  /// \cond
  explicit Ccz4WrappedGr(CkMigrateMessage* msg);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(Ccz4WrappedGr);
  /// \endcond

  static constexpr size_t volume_dim = SolutionType::volume_dim;
  static_assert(volume_dim == 3,
                "Ccz4 evolution system has only been implemented in 3D!");
  /// The initial lapse and shift, see `Ccz4::Solutions::InitialGauge`
  struct InitialGauge {
    using type = Ccz4::Solutions::InitialGauge;
    static constexpr Options::String help = {
        "AbsAnalytic uses the absolute analytic lapse and analytic shift. "
        "PreCollapsed uses the CCZ4 conformal factor and zero shift."};
  };
  using options = tmpl::conditional_t<
      has_initial_gauge_option,
      tmpl::push_back<typename SolutionType::options, InitialGauge>,
      typename SolutionType::options>;
  static constexpr Options::String help = SolutionType::help;
  static std::string name() {
    return "Ccz4(" + pretty_type::name<SolutionType>() + ")";
  }

  using DerivLapse = ::Tags::deriv<gr::Tags::Lapse<DataVector>,
                                   tmpl::size_t<volume_dim>, Frame::Inertial>;
  using DerivShift = ::Tags::deriv<gr::Tags::Shift<DataVector, volume_dim>,
                                   tmpl::size_t<volume_dim>, Frame::Inertial>;
  using DerivSpatialMetric =
      ::Tags::deriv<gr::Tags::SpatialMetric<DataVector, volume_dim>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>;
  using DerivConformalMetric =
      ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>;
  using DerivConformalFactor =
      ::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>;
  using TimeDerivLapse = ::Tags::dt<gr::Tags::Lapse<DataVector>>;
  using TimeDerivShift = ::Tags::dt<gr::Tags::Shift<DataVector, volume_dim>>;
  using TimeDerivSpatialMetric =
      ::Tags::dt<gr::Tags::SpatialMetric<DataVector, volume_dim>>;

  using IntermediateVars = tuples::tagged_tuple_from_typelist<
      typename SolutionType::template tags<DataVector>>;

  template <typename DataType>
  using tags = tmpl::push_back<
      typename SolutionType::template tags<DataType>,
      Ccz4::Tags::ConformalMetric<DataType, volume_dim>,
      Ccz4::Tags::ConformalFactor<DataType>,
      Ccz4::Tags::ATilde<DataType, volume_dim>,
      gr::Tags::TraceExtrinsicCurvature<DataType>, Ccz4::Tags::Theta<DataType>,
      Ccz4::Tags::GammaHat<DataType, volume_dim>,
      Ccz4::Tags::AuxiliaryShiftB<DataType, volume_dim>,
      ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataType, volume_dim>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>,
      ::Tags::deriv<Ccz4::Tags::ConformalFactor<DataType>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>,
      Ccz4::Tags::FieldA<DataType, volume_dim>,
      Ccz4::Tags::FieldB<DataType, volume_dim>,
      Ccz4::Tags::FieldD<DataType, volume_dim>,
      Ccz4::Tags::FieldP<DataType, volume_dim>,
      Ccz4::Tags::BoundaryConformalMetric<DataType, volume_dim>,
      Ccz4::Tags::BoundaryConformalFactor<DataType>,
      Ccz4::Tags::BoundaryLapse<DataType>,
      Ccz4::Tags::BoundaryShift<DataType, volume_dim>>;

  template <typename... Tags>
  tuples::TaggedTuple<Tags...> variables(
      const tnsr::I<DataVector, volume_dim>& x, const double t,
      tmpl::list<Tags...> /*meta*/) const {
    const IntermediateVars intermediate_vars = make_intermediate_vars(x, t);

    return {
        get<Tags>(variables(x, t, tmpl::list<Tags>{}, intermediate_vars))...};
  }

  template <typename Tag>
  tuples::TaggedTuple<Tag> variables(const tnsr::I<DataVector, volume_dim>& x,
                                     const double t,
                                     tmpl::list<Tag> /*meta*/) const {
    const IntermediateVars intermediate_vars = make_intermediate_vars(x, t);
    return {get<Tag>(variables(x, t, tmpl::list<Tag>{}, intermediate_vars))};
  }

  // overloads for wrapping analytic data

  template <typename... Tags>
  tuples::TaggedTuple<Tags...> variables(
      const tnsr::I<DataVector, volume_dim>& x,
      tmpl::list<Tags...> /*meta*/) const {
    const IntermediateVars intermediate_vars = make_intermediate_vars(x);

    return {get<Tags>(variables(x, tmpl::list<Tags>{}, intermediate_vars))...};
  }

  template <typename Tag>
  tuples::TaggedTuple<Tag> variables(const tnsr::I<DataVector, volume_dim>& x,
                                     tmpl::list<Tag> /*meta*/) const {
    const IntermediateVars intermediate_vars = make_intermediate_vars(x);
    return {get<Tag>(variables(x, tmpl::list<Tag>{}, intermediate_vars))};
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) override;

  Ccz4::Solutions::InitialGauge initial_gauge() const { return initial_gauge_; }

 private:
  template <typename... OptionalTime>
  IntermediateVars make_intermediate_vars(
      const tnsr::I<DataVector, volume_dim>& x, OptionalTime... time) const {
    auto vars = SolutionType::variables(
        x, time..., typename SolutionType::template tags<DataVector>{});
    if constexpr (has_initial_gauge_option) {
      apply_initial_gauge(x, vars);
    }
    return vars;
  }

  void apply_initial_gauge(const tnsr::I<DataVector, volume_dim>& x,
                           IntermediateVars& vars) const;

  // The generic overloads below pass the wrapped solution's tags through
  // from the IntermediateVars; the explicit overloads compute the tags the
  // wrapper adds (the CCZ4 variables, their first-order fields, and the
  // boundary fields).
  using TagShift = gr::Tags::Shift<DataVector, volume_dim>;
  using TagSpatialMetric = gr::Tags::SpatialMetric<DataVector, volume_dim>;
  using TagInverseSpatialMetric =
      gr::Tags::InverseSpatialMetric<DataVector, volume_dim>;
  using TagExCurvature = gr::Tags::ExtrinsicCurvature<DataVector, volume_dim>;

  template <typename Tag>
  tuples::TaggedTuple<Tag> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/, double /*t*/,
      tmpl::list<Tag> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    static_assert(
        tmpl::list_contains_v<typename SolutionType::template tags<DataVector>,
                              Tag>);
    return {get<Tag>(intermediate_vars)};
  }

  template <typename Tag>
  tuples::TaggedTuple<Tag> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/, tmpl::list<Tag> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    static_assert(
        tmpl::list_contains_v<typename SolutionType::template tags<DataVector>,
                              Tag>);
    return {get<Tag>(intermediate_vars)};
  }

  tuples::TaggedTuple<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::ConformalFactor<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::ConformalFactor<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::ATilde<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::ATilde<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<gr::Tags::TraceExtrinsicCurvature<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<gr::Tags::TraceExtrinsicCurvature<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::Theta<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::Theta<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::GammaHat<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::GammaHat<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::AuxiliaryShiftB<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::AuxiliaryShiftB<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<
      ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>>
  variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<
          ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>,
                        tmpl::size_t<volume_dim>, Frame::Inertial>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                                    tmpl::size_t<volume_dim>, Frame::Inertial>>
  variables(const tnsr::I<DataVector, volume_dim>& /*x*/,
            tmpl::list<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                                     tmpl::size_t<volume_dim>,
                                     Frame::Inertial>> /*meta*/,
            const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::FieldA<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::FieldA<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::FieldB<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::FieldB<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::FieldD<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::FieldD<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;
  tuples::TaggedTuple<Ccz4::Tags::FieldP<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::FieldP<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const;

  // Boundary second-order fields — initialized to analytic field values.
  // These delegate to the corresponding original field's overload, extracting
  // the underlying tensor data and rewrapping in the boundary tag type.
  tuples::TaggedTuple<
      Ccz4::Tags::BoundaryConformalMetric<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x,
      tmpl::list<
          Ccz4::Tags::BoundaryConformalMetric<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    auto cm_tuple = variables(
        x, tmpl::list<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>>{},
        intermediate_vars);
    return {std::move(
        get<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>>(cm_tuple))};
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryConformalFactor<DataVector>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x,
      tmpl::list<Ccz4::Tags::BoundaryConformalFactor<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    auto cf_tuple =
        variables(x, tmpl::list<Ccz4::Tags::ConformalFactor<DataVector>>{},
                  intermediate_vars);
    return {std::move(get<Ccz4::Tags::ConformalFactor<DataVector>>(cf_tuple))};
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryLapse<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::BoundaryLapse<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    return {get<gr::Tags::Lapse<DataVector>>(intermediate_vars)};
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryShift<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& /*x*/,
      tmpl::list<Ccz4::Tags::BoundaryShift<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    return {get<gr::Tags::Shift<DataVector, volume_dim>>(intermediate_vars)};
  }

  tuples::TaggedTuple<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x, const double /*t*/,
      tmpl::list<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::ConformalFactor<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::ConformalFactor<DataVector>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::ATilde<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::ATilde<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<gr::Tags::TraceExtrinsicCurvature<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& x, const double /*t*/,
      tmpl::list<gr::Tags::TraceExtrinsicCurvature<DataVector>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::Theta<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::Theta<DataVector>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::GammaHat<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::GammaHat<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::AuxiliaryShiftB<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::AuxiliaryShiftB<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<
      ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>,
                    tmpl::size_t<volume_dim>, Frame::Inertial>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<
          ::Tags::deriv<Ccz4::Tags::ConformalMetric<DataVector, volume_dim>,
                        tmpl::size_t<volume_dim>, Frame::Inertial>>
          meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                                    tmpl::size_t<volume_dim>, Frame::Inertial>>
  variables(const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
            tmpl::list<::Tags::deriv<Ccz4::Tags::ConformalFactor<DataVector>,
                                     tmpl::size_t<volume_dim>, Frame::Inertial>>
                meta,
            const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::FieldA<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::FieldA<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::FieldB<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::FieldB<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::FieldD<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::FieldD<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::FieldP<DataVector, volume_dim>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::FieldP<DataVector, volume_dim>> meta,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, meta, intermediate_vars);
  }

  // Boundary second-order fields — time-dependent overloads delegate to
  // time-independent ones (analytic solutions have no explicit time dependence
  // in these fields beyond what the base solution provides).
  tuples::TaggedTuple<
      Ccz4::Tags::BoundaryConformalMetric<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::BoundaryConformalMetric<DataVector, volume_dim>>
      /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    return variables(
        x,
        tmpl::list<
            Ccz4::Tags::BoundaryConformalMetric<DataVector, volume_dim>>{},
        intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryConformalFactor<DataVector>>
  variables(const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
            tmpl::list<Ccz4::Tags::BoundaryConformalFactor<DataVector>>
            /*meta*/,
            const IntermediateVars& intermediate_vars) const {
    return variables(
        x, tmpl::list<Ccz4::Tags::BoundaryConformalFactor<DataVector>>{},
        intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryLapse<DataVector>> variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::BoundaryLapse<DataVector>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    return variables(x, tmpl::list<Ccz4::Tags::BoundaryLapse<DataVector>>{},
                     intermediate_vars);
  }
  tuples::TaggedTuple<Ccz4::Tags::BoundaryShift<DataVector, volume_dim>>
  variables(
      const tnsr::I<DataVector, volume_dim>& x, double /*t*/,
      tmpl::list<Ccz4::Tags::BoundaryShift<DataVector, volume_dim>> /*meta*/,
      const IntermediateVars& intermediate_vars) const {
    return variables(
        x, tmpl::list<Ccz4::Tags::BoundaryShift<DataVector, volume_dim>>{},
        intermediate_vars);
  }

  // Can only differ from AbsAnalytic if has_initial_gauge_option
  Ccz4::Solutions::InitialGauge initial_gauge_{
      Ccz4::Solutions::InitialGauge::AbsAnalytic};
};

template <typename SolutionType>
bool operator==(const Ccz4WrappedGr<SolutionType>& lhs,
                const Ccz4WrappedGr<SolutionType>& rhs);

template <typename SolutionType>
bool operator!=(const Ccz4WrappedGr<SolutionType>& lhs,
                const Ccz4WrappedGr<SolutionType>& rhs);

template <typename SolutionType>
Ccz4WrappedGr(SolutionType solution) -> Ccz4WrappedGr<SolutionType>;
}  // namespace Ccz4::Solutions

template <>
struct Options::create_from_yaml<Ccz4::Solutions::InitialGauge> {
  template <typename Metavariables>
  static Ccz4::Solutions::InitialGauge create(const Options::Option& options) {
    return create<void>(options);
  }
};

template <>
Ccz4::Solutions::InitialGauge
Options::create_from_yaml<Ccz4::Solutions::InitialGauge>::create<void>(
    const Options::Option& options);
