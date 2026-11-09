// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/Ccz4/Ccz4WrappedGr.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/NumericInitialData.hpp"
#include "Evolution/Systems/Ccz4/GradientProjection/Tags.hpp"
#include "Framework/TestCreation.hpp"
#include "Helpers/DataStructures/DataBox/TestHelpers.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/KerrSchild.hpp"
#include "PointwiseFunctions/AnalyticSolutions/GeneralRelativity/Minkowski.hpp"
#include "PointwiseFunctions/AnalyticSolutions/Tags.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "PointwiseFunctions/InitialDataUtilities/InitialData.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Tags/InitialData.hpp"
#include "Time/Tags/Time.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace {
namespace gp = Ccz4::GradientProjection;
using KerrSchild = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::KerrSchild>;
using Minkowski = Ccz4::Solutions::Ccz4WrappedGr<gr::Solutions::Minkowski<3>>;
using initial_data_list =
    tmpl::list<KerrSchild, Minkowski, gp::NumericInitialData>;
using InitialDataPtr = std::unique_ptr<evolution::initial_data::InitialData>;
using field_tags = tmpl::list<gr::Tags::Lapse<DataVector>>;
using compute_tag =
    gp::Tags::AnalyticReferenceCompute<field_tags, false, initial_data_list>;

struct Metavariables {
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<
        tmpl::pair<evolution::initial_data::InitialData, initial_data_list>>;
  };
};

KerrSchild kerr_schild() {
  return KerrSchild{
      gr::Solutions::KerrSchild{1.0, {{0.1, 0.2, 0.3}}, {{0.0, 0.0, 0.0}}}};
}

std::unique_ptr<gp::NumericInitialData> numeric() {
  return std::make_unique<gp::NumericInitialData>(
      "Data*.h5", "ObserveFields", 0.0, std::nullopt, true,
      gp::NumericInitialData::Ccz4Vars{
          "Conformal(SpatialMetric)", "ConformalFactor", "ATilde",
          "TraceExtrinsicCurvature", "Theta", "GammaHat", "Lapse", "Shift",
          "AuxiliaryShiftB"});
}

// FromInitialData resolves to a copy of the initial data, else the reference
// is copied.
void test_options() {
  const InitialDataPtr initial_data = std::make_unique<Minkowski>();

  const auto from_initial_data =
      TestHelpers::test_option_tag<gp::OptionTags::AnalyticReference,
                                   Metavariables>("FromInitialData");
  CHECK_FALSE(from_initial_data.has_value());
  const auto created_from_initial_data =
      gp::Tags::AnalyticReference::create_from_options(from_initial_data,
                                                       initial_data);
  REQUIRE(created_from_initial_data != nullptr);
  CHECK(dynamic_cast<const Minkowski*>(created_from_initial_data.get()) !=
        nullptr);
  CHECK(created_from_initial_data.get() != initial_data.get());

  const auto reference =
      TestHelpers::test_option_tag<gp::OptionTags::AnalyticReference,
                                   Metavariables>(
          "Ccz4(KerrSchild):\n"
          "  Mass: 1.0\n"
          "  Spin: [0.1, 0.2, 0.3]\n"
          "  Center: [0.0, 0.0, 0.0]\n"
          "  Velocity: [0.0, 0.0, 0.0]");
  REQUIRE(reference.has_value());
  const auto created =
      gp::Tags::AnalyticReference::create_from_options(reference, initial_data);
  REQUIRE(created != nullptr);
  CHECK(dynamic_cast<const KerrSchild&>(*created) == kerr_schild());
  CHECK(created.get() != reference->get());
}

// The analytic solution is that of the reference, whatever the initial data;
// a numeric reference gives none.
void test_compute(InitialDataPtr reference, InitialDataPtr initial_data,
                  const std::optional<DataVector>& expected_lapse) {
  const tnsr::I<DataVector, 3, Frame::Inertial> coords{
      {{{2.0, 3.0, 5.0}, {0.5, -1.0, 2.0}, {-1.5, 0.25, 4.0}}}};
  const auto box = db::create<
      db::AddSimpleTags<gp::Tags::AnalyticReference,
                        evolution::initial_data::Tags::InitialData,
                        domain::Tags::Coordinates<3, Frame::Inertial>,
                        ::Tags::Time>,
      db::AddComputeTags<compute_tag>>(std::move(reference),
                                       std::move(initial_data), coords, 1.5);
  const auto& lapse =
      db::get<::Tags::Analytic<gr::Tags::Lapse<DataVector>>>(box);
  REQUIRE(lapse.has_value() == expected_lapse.has_value());
  if (expected_lapse.has_value()) {
    CHECK(get(*lapse) == *expected_lapse);
  }
}

void test_compute_tag() {
  TestHelpers::db::test_simple_tag<gp::Tags::AnalyticReference>(
      "AnalyticReference");
  TestHelpers::db::test_compute_tag<compute_tag>("AnalyticSolutions");

  const tnsr::I<DataVector, 3, Frame::Inertial> coords{
      {{{2.0, 3.0, 5.0}, {0.5, -1.0, 2.0}, {-1.5, 0.25, 4.0}}}};
  const DataVector kerr_schild_lapse =
      get(get<gr::Tags::Lapse<DataVector>>(kerr_schild().variables(
          coords, 1.5, tmpl::list<gr::Tags::Lapse<DataVector>>{})));
  const DataVector minkowski_lapse{3, 1.0};
  CHECK(kerr_schild_lapse != minkowski_lapse);

  test_compute(std::make_unique<KerrSchild>(kerr_schild()),
               std::make_unique<Minkowski>(), kerr_schild_lapse);
  test_compute(std::make_unique<Minkowski>(),
               std::make_unique<KerrSchild>(kerr_schild()), minkowski_lapse);
  test_compute(std::make_unique<KerrSchild>(kerr_schild()), numeric(),
               kerr_schild_lapse);
  test_compute(numeric(), std::make_unique<KerrSchild>(kerr_schild()),
               std::nullopt);
}
}  // namespace

SPECTRE_TEST_CASE(
    "Unit.Evolution.Systems.Ccz4.GradientProjection.AnalyticReference",
    "[Unit][Evolution]") {
  test_options();
  test_compute_tag();
}
