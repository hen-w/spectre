// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"

#include <ostream>
#include <string>

#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.tpp"
#include "Options/Options.hpp"
#include "Options/ParseError.hpp"
#include "Options/ParseOptions.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/GaugePlaneWave.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/GaugeWave.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/HighSpinKerrPuncture.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/TrumpetSchwarzschild.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"

namespace Ccz4::Solutions {
std::ostream& operator<<(std::ostream& os, const InitialGauge initial_gauge) {
  switch (initial_gauge) {
    case InitialGauge::AbsAnalytic:
      return os << "AbsAnalytic";
    case InitialGauge::PreCollapsed:
      return os << "PreCollapsed";
    default:
      ERROR("Unknown InitialGauge");
  }
}
}  // namespace Ccz4::Solutions

template <>
Ccz4::Solutions::InitialGauge
Options::create_from_yaml<Ccz4::Solutions::InitialGauge>::create<void>(
    const Options::Option& options) {
  const auto initial_gauge = options.parse_as<std::string>();
  if (initial_gauge == "AbsAnalytic") {
    return Ccz4::Solutions::InitialGauge::AbsAnalytic;
  } else if (initial_gauge == "PreCollapsed") {
    return Ccz4::Solutions::InitialGauge::PreCollapsed;
  }
  PARSE_ERROR(options.context(),
              "InitialGauge must be 'AbsAnalytic' or 'PreCollapsed', but got '"
                  << initial_gauge << "'");
}

using WrappedKerr =
    Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::HighSpinKerrPuncture>;

template <>
void WrappedKerr::apply_initial_gauge(const tnsr::I<DataVector, 3>& x,
                                      IntermediateVars& vars) const {
  auto& lapse = get(get<gr::Tags::Lapse<DataVector>>(vars));
  auto& dt_metric = get<TimeDerivSpatialMetric>(vars);
  const auto& curvature = get<TagExCurvature>(vars);
  if (initial_gauge_ == Ccz4::Solutions::InitialGauge::PreCollapsed) {
    using Phi = Ccz4::Tags::ConformalFactor<DataVector>;
    lapse = get(get<Phi>(variables(x, tmpl::list<Phi>{}, vars)));
    get<DerivLapse>(vars) = get<DerivConformalFactor>(
        variables(x, tmpl::list<DerivConformalFactor>{}, vars));
    for (auto& component : get<TagShift>(vars)) {
      component = 0.;
    }
    for (auto& component : get<DerivShift>(vars)) {
      component = 0.;
    }
    // The Kerr lapse and shift time derivatives are already zero. With
    // zero shift, the ADM metric evolution reduces to -2 alpha K_ij.
    for (size_t ij = 0; ij < dt_metric.size(); ++ij) {
      dt_metric[ij] = -2. * lapse * curvature[ij];
    }
  } else {
    const DataVector abs_lapse = abs(lapse);
    // The Lie derivative along the analytic shift is unchanged.
    const DataVector lapse_correction = 2. * (lapse - abs_lapse);
    for (size_t ij = 0; ij < dt_metric.size(); ++ij) {
      dt_metric[ij] += lapse_correction * curvature[ij];
    }
    const DataVector lapse_sign = sign(lapse);
    for (auto& component : get<DerivLapse>(vars)) {
      component *= lapse_sign;
    }
    lapse = abs_lapse;
  }
}

GENERATE_INSTANTIATIONS(CCZ4_WRAPPED_GR_INSTANTIATE,
                        (gr::Solutions::GaugeWave<3>,
                         gr::Solutions::GaugePlaneWave<3>,
                         gr::Solutions::HighSpinKerrPuncture,
                         gr::Solutions::KerrSchild, gr::Solutions::Minkowski<3>,
                         gr::Solutions::TrumpetSchwarzschild))
