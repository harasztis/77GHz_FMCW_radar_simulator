#include "scenario.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <variant>

namespace radarsim::demo {
namespace {

struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue, std::less<>>;
  using Storage =
      std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

  Storage value;
};

class JsonParser {
public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  JsonValue parse() {
    JsonValue root = parse_value(0);
    skip_whitespace();
    if (position_ != input_.size()) {
      fail("unexpected content after the root value");
    }
    return root;
  }

private:
  [[noreturn]] void fail(std::string_view message) const {
    throw ScenarioError("JSON parse error at byte " +
                        std::to_string(position_) + ": " +
                        std::string(message));
  }

  void skip_whitespace() {
    while (position_ < input_.size()) {
      const char value = input_[position_];
      if (value != ' ' && value != '\t' && value != '\n' && value != '\r') {
        return;
      }
      ++position_;
    }
  }

  bool consume(char expected) {
    skip_whitespace();
    if (position_ == input_.size() || input_[position_] != expected) {
      return false;
    }
    ++position_;
    return true;
  }

  JsonValue parse_value(std::size_t depth) {
    if (depth > 64) {
      fail("maximum nesting depth exceeded");
    }
    skip_whitespace();
    if (position_ == input_.size()) {
      fail("expected a value");
    }

    switch (input_[position_]) {
    case '{':
      return parse_object(depth + 1);
    case '[':
      return parse_array(depth + 1);
    case '"':
      return JsonValue{parse_string()};
    case 't':
      parse_literal("true");
      return JsonValue{true};
    case 'f':
      parse_literal("false");
      return JsonValue{false};
    case 'n':
      parse_literal("null");
      return JsonValue{nullptr};
    default:
      if (input_[position_] == '-' ||
          (input_[position_] >= '0' && input_[position_] <= '9')) {
        return JsonValue{parse_number()};
      }
      fail("expected an object, array, string, number, or literal");
    }
  }

  JsonValue parse_object(std::size_t depth) {
    ++position_;
    JsonValue::Object result;
    if (consume('}')) {
      return JsonValue{std::move(result)};
    }

    while (true) {
      skip_whitespace();
      if (position_ == input_.size() || input_[position_] != '"') {
        fail("expected a quoted object key");
      }
      std::string key = parse_string();
      if (!consume(':')) {
        fail("expected ':' after an object key");
      }
      JsonValue value = parse_value(depth);
      if (!result.emplace(std::move(key), std::move(value)).second) {
        fail("duplicate object key");
      }
      if (consume('}')) {
        return JsonValue{std::move(result)};
      }
      if (!consume(',')) {
        fail("expected ',' or '}' in an object");
      }
    }
  }

  JsonValue parse_array(std::size_t depth) {
    ++position_;
    JsonValue::Array result;
    if (consume(']')) {
      return JsonValue{std::move(result)};
    }

    while (true) {
      result.push_back(parse_value(depth));
      if (consume(']')) {
        return JsonValue{std::move(result)};
      }
      if (!consume(',')) {
        fail("expected ',' or ']' in an array");
      }
    }
  }

  std::uint32_t parse_hex_code_unit() {
    if (input_.size() - position_ < 4) {
      fail("incomplete Unicode escape");
    }
    std::uint32_t value = 0;
    for (int digit_index = 0; digit_index < 4; ++digit_index) {
      const char digit = input_[position_++];
      value <<= 4;
      if (digit >= '0' && digit <= '9') {
        value |= static_cast<std::uint32_t>(digit - '0');
      } else if (digit >= 'a' && digit <= 'f') {
        value |= static_cast<std::uint32_t>(digit - 'a' + 10);
      } else if (digit >= 'A' && digit <= 'F') {
        value |= static_cast<std::uint32_t>(digit - 'A' + 10);
      } else {
        fail("invalid Unicode escape");
      }
    }
    return value;
  }

  void append_utf8(std::string &output, std::uint32_t code_point) const {
    if (code_point <= 0x7f) {
      output.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7ff) {
      output.push_back(static_cast<char>(0xc0 | (code_point >> 6)));
      output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else if (code_point <= 0xffff) {
      output.push_back(static_cast<char>(0xe0 | (code_point >> 12)));
      output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else {
      output.push_back(static_cast<char>(0xf0 | (code_point >> 18)));
      output.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    }
  }

  std::string parse_string() {
    ++position_;
    std::string result;
    while (position_ < input_.size()) {
      const unsigned char value =
          static_cast<unsigned char>(input_[position_++]);
      if (value == '"') {
        return result;
      }
      if (value < 0x20) {
        fail("unescaped control character in a string");
      }
      if (value != '\\') {
        result.push_back(static_cast<char>(value));
        continue;
      }
      if (position_ == input_.size()) {
        fail("incomplete string escape");
      }
      const char escape = input_[position_++];
      switch (escape) {
      case '"':
      case '\\':
      case '/':
        result.push_back(escape);
        break;
      case 'b':
        result.push_back('\b');
        break;
      case 'f':
        result.push_back('\f');
        break;
      case 'n':
        result.push_back('\n');
        break;
      case 'r':
        result.push_back('\r');
        break;
      case 't':
        result.push_back('\t');
        break;
      case 'u': {
        std::uint32_t code_point = parse_hex_code_unit();
        if (code_point >= 0xd800 && code_point <= 0xdbff) {
          if (input_.size() - position_ < 6 || input_[position_] != '\\' ||
              input_[position_ + 1] != 'u') {
            fail("high surrogate must be followed by a low surrogate");
          }
          position_ += 2;
          const std::uint32_t low_surrogate = parse_hex_code_unit();
          if (low_surrogate < 0xdc00 || low_surrogate > 0xdfff) {
            fail("invalid low surrogate");
          }
          code_point = 0x10000 + ((code_point - 0xd800) << 10) +
                       (low_surrogate - 0xdc00);
        } else if (code_point >= 0xdc00 && code_point <= 0xdfff) {
          fail("unexpected low surrogate");
        }
        append_utf8(result, code_point);
        break;
      }
      default:
        fail("invalid string escape");
      }
    }
    fail("unterminated string");
  }

  double parse_number() {
    const std::size_t start = position_;
    if (input_[position_] == '-') {
      ++position_;
    }
    if (position_ == input_.size()) {
      fail("incomplete number");
    }
    if (input_[position_] == '0') {
      ++position_;
      if (position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        fail("leading zero in number");
      }
    } else if (input_[position_] >= '1' && input_[position_] <= '9') {
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    } else {
      fail("invalid number");
    }
    if (position_ < input_.size() && input_[position_] == '.') {
      ++position_;
      const std::size_t fraction_start = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == fraction_start) {
        fail("fraction requires at least one digit");
      }
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      const std::size_t exponent_start = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (position_ == exponent_start) {
        fail("exponent requires at least one digit");
      }
    }

    double result = 0.0;
    const char *const begin = input_.data() + start;
    const char *const end = input_.data() + position_;
    const auto [parsed_end, error] = std::from_chars(begin, end, result);
    if (error != std::errc{} || parsed_end != end || !std::isfinite(result)) {
      fail("number is outside the supported finite range");
    }
    return result;
  }

  void parse_literal(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) {
      fail("invalid literal");
    }
    position_ += literal.size();
  }

  std::string_view input_;
  std::size_t position_{};
};

const JsonValue::Object &as_object(const JsonValue &value,
                                   std::string_view context) {
  const auto *const object = std::get_if<JsonValue::Object>(&value.value);
  if (object == nullptr) {
    throw ScenarioError(std::string(context) + " must be an object");
  }
  return *object;
}

const JsonValue::Array &as_array(const JsonValue &value,
                                 std::string_view context) {
  const auto *const array = std::get_if<JsonValue::Array>(&value.value);
  if (array == nullptr) {
    throw ScenarioError(std::string(context) + " must be an array");
  }
  return *array;
}

const JsonValue &required_member(const JsonValue::Object &object,
                                 std::string_view key,
                                 std::string_view context) {
  const auto member = object.find(key);
  if (member == object.end()) {
    throw ScenarioError(std::string(context) + " is missing '" +
                        std::string(key) + "'");
  }
  return member->second;
}

double as_number(const JsonValue &value, std::string_view context) {
  const auto *const number = std::get_if<double>(&value.value);
  if (number == nullptr) {
    throw ScenarioError(std::string(context) + " must be a number");
  }
  return *number;
}

std::string as_string(const JsonValue &value, std::string_view context) {
  const auto *const text = std::get_if<std::string>(&value.value);
  if (text == nullptr || text->empty()) {
    throw ScenarioError(std::string(context) + " must be a non-empty string");
  }
  return *text;
}

double number_member(const JsonValue::Object &object, std::string_view key,
                     std::string_view context) {
  return as_number(required_member(object, key, context),
                   std::string(context) + "." + std::string(key));
}

std::string string_member(const JsonValue::Object &object, std::string_view key,
                          std::string_view context) {
  return as_string(required_member(object, key, context),
                   std::string(context) + "." + std::string(key));
}

Vec3 as_vec2(const JsonValue &value, std::string_view context) {
  const auto &array = as_array(value, context);
  if (array.size() != 2) {
    throw ScenarioError(std::string(context) + " must contain exactly [x, y]");
  }
  return {as_number(array[0], context), as_number(array[1], context), 0.0};
}

Vec3 vec2_member(const JsonValue::Object &object, std::string_view key,
                 std::string_view context) {
  return as_vec2(required_member(object, key, context),
                 std::string(context) + "." + std::string(key));
}

std::size_t as_positive_size(double value, std::string_view context) {
  if (value < 1.0 || std::floor(value) != value ||
      value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw ScenarioError(std::string(context) +
                        " must be a positive whole number");
  }
  return static_cast<std::size_t>(value);
}

std::size_t as_nonnegative_size(double value, std::string_view context) {
  if (value < 0.0 || std::floor(value) != value ||
      value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
    throw ScenarioError(std::string(context) +
                        " must be a non-negative whole number");
  }
  return static_cast<std::size_t>(value);
}

std::string xml_escape(std::string_view value) {
  std::string escaped;
  for (const char character : value) {
    switch (character) {
    case '&':
      escaped += "&amp;";
      break;
    case '<':
      escaped += "&lt;";
      break;
    case '>':
      escaped += "&gt;";
      break;
    case '"':
      escaped += "&quot;";
      break;
    case '\'':
      escaped += "&apos;";
      break;
    default:
      if (static_cast<unsigned char>(character) < 0x20) {
        escaped.push_back(' ');
      } else {
        escaped.push_back(character);
      }
      break;
    }
  }
  return escaped;
}

std::string base64_encode(const std::vector<std::uint8_t> &data) {
  constexpr std::string_view alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string encoded;
  encoded.reserve(((data.size() + 2) / 3) * 4);
  for (std::size_t index = 0; index < data.size(); index += 3) {
    const std::size_t remaining = data.size() - index;
    const std::uint32_t first = data[index];
    const std::uint32_t second = remaining > 1 ? data[index + 1] : 0;
    const std::uint32_t third = remaining > 2 ? data[index + 2] : 0;
    const std::uint32_t bits = (first << 16U) | (second << 8U) | third;
    encoded.push_back(alphabet[(bits >> 18U) & 0x3fU]);
    encoded.push_back(alphabet[(bits >> 12U) & 0x3fU]);
    encoded.push_back(remaining > 1 ? alphabet[(bits >> 6U) & 0x3fU] : '=');
    encoded.push_back(remaining > 2 ? alphabet[bits & 0x3fU] : '=');
  }
  return encoded;
}

std::string heatmap_color(std::uint8_t level) {
  constexpr std::array<std::array<int, 4>, 5> stops{{
      {0, 11, 19, 43},
      {64, 28, 114, 147},
      {128, 91, 192, 190},
      {192, 244, 211, 94},
      {255, 238, 150, 75},
  }};
  for (std::size_t index = 1; index < stops.size(); ++index) {
    if (level <= stops[index][0]) {
      const auto &lower = stops[index - 1];
      const auto &upper = stops[index];
      const double fraction =
          static_cast<double>(level - lower[0]) /
          static_cast<double>(upper[0] - lower[0]);
      const auto channel = [fraction](int from, int to) {
        return static_cast<int>(
            std::lround(static_cast<double>(from) +
                        fraction * static_cast<double>(to - from)));
      };
      return "rgb(" + std::to_string(channel(lower[1], upper[1])) + "," +
             std::to_string(channel(lower[2], upper[2])) + "," +
             std::to_string(channel(lower[3], upper[3])) + ")";
    }
  }
  return "rgb(238,150,75)";
}

Vec3 point_position_global(const PointSpec &point, double time_s) {
  Vec3 position =
      point.initial_position_global_m + point.velocity_global_m_per_s * time_s;
  if (point.oscillation_period_s > 0.0) {
    const double phase =
        2.0 * std::numbers::pi * time_s / point.oscillation_period_s +
        point.oscillation_phase_rad;
    const double initial_offset = std::sin(point.oscillation_phase_rad);
    position = position + point.oscillation_amplitude_global_m *
                              (std::sin(phase) - initial_offset);
  }
  return position;
}

Vec3 point_velocity_global(const PointSpec &point, double time_s) {
  if (!(point.oscillation_period_s > 0.0)) {
    return point.velocity_global_m_per_s;
  }
  const double phase =
      2.0 * std::numbers::pi * time_s / point.oscillation_period_s +
      point.oscillation_phase_rad;
  const double angular_velocity =
      2.0 * std::numbers::pi / point.oscillation_period_s;
  return point.velocity_global_m_per_s +
         point.oscillation_amplitude_global_m *
             (angular_velocity * std::cos(phase));
}

std::string point_color(std::string_view kind) {
  if (kind == "car") {
    return "#5bc0eb";
  }
  if (kind == "truck") {
    return "#f0a202";
  }
  if (kind == "pedestrian") {
    return "#9bc53d";
  }
  if (kind == "guardrail") {
    return "#a0a8b0";
  }
  return "#c77dff";
}

} // namespace

Scenario parse_scenario_json(std::string_view json) {
  const JsonValue root = JsonParser(json).parse();
  const auto &root_object = as_object(root, "scenario");

  Scenario scenario;
  scenario.cycles = as_positive_size(
      number_member(root_object, "cycles", "scenario"), "scenario.cycles");
  scenario.frame_period_s =
      number_member(root_object, "frame_period_ms", "scenario") * 1.0e-3;
  if (const auto field_of_view = root_object.find("field_of_view_deg");
      field_of_view != root_object.end()) {
    scenario.field_of_view_deg =
        as_number(field_of_view->second, "scenario.field_of_view_deg");
  }
  const auto &ego = as_object(required_member(root_object, "ego", "scenario"),
                              "scenario.ego");
  scenario.ego_initial_position_global_m =
      vec2_member(ego, "initial_position_global_m", "scenario.ego");
  scenario.ego_velocity_global_m_per_s =
      vec2_member(ego, "velocity_global_m_per_s", "scenario.ego");
  scenario.rcs_jitter_sigma_db =
      number_member(root_object, "rcs_jitter_sigma_db", "scenario");
  scenario.rcs_jitter_limit_db =
      number_member(root_object, "rcs_jitter_limit_db", "scenario");
  const double seed_value = number_member(root_object, "seed", "scenario");
  if (seed_value < 0.0 || std::floor(seed_value) != seed_value ||
      seed_value > 9007199254740991.0) {
    throw ScenarioError("scenario.seed must be a non-negative whole number "
                        "no greater than 2^53 - 1");
  }
  scenario.seed = static_cast<std::uint64_t>(seed_value);
  if (!(scenario.frame_period_s > 0.0) ||
      !(scenario.field_of_view_deg > 0.0 &&
        scenario.field_of_view_deg <= 180.0) ||
      !(scenario.rcs_jitter_sigma_db >= 0.0) ||
      !(scenario.rcs_jitter_limit_db >= 0.0)) {
    throw ScenarioError(
        "frame period and field of view must be positive, field of view must "
        "not exceed 180 degrees, and RCS jitter values must be non-negative");
  }
  if (norm(scenario.ego_velocity_global_m_per_s) >= speed_of_light_m_per_s) {
    throw ScenarioError("scenario.ego.velocity_global_m_per_s is invalid");
  }

  std::map<std::string, bool, std::less<>> point_names;
  const auto &targets = as_array(
      required_member(root_object, "targets", "scenario"), "scenario.targets");
  for (std::size_t index = 0; index < targets.size(); ++index) {
    const std::string context =
        "scenario.targets[" + std::to_string(index) + "]";
    const auto &object = as_object(targets[index], context);
    PointSpec point;
    point.name = string_member(object, "name", context);
    point.kind = string_member(object, "type", context);
    point.initial_position_global_m =
        vec2_member(object, "initial_position_global_m", context);
    point.velocity_global_m_per_s =
        vec2_member(object, "velocity_global_m_per_s", context);
    point.rcs_m2 = number_member(object, "rcs_m2", context);
    if (point.rcs_m2 < 0.0) {
      throw ScenarioError(context + ".rcs_m2 must not be negative");
    }
    if (const auto final_position = object.find("final_position_global_m");
        final_position != object.end()) {
      point.final_position_global_m =
          as_vec2(final_position->second, context + ".final_position_global_m");
    }
    if (const auto oscillation = object.find("sinusoidal_motion");
        oscillation != object.end()) {
      const auto &motion =
          as_object(oscillation->second, context + ".sinusoidal_motion");
      point.oscillation_amplitude_global_m = vec2_member(
          motion, "amplitude_global_m", context + ".sinusoidal_motion");
      point.oscillation_period_s =
          number_member(motion, "period_s", context + ".sinusoidal_motion");
      point.oscillation_phase_rad =
          number_member(motion, "phase_rad", context + ".sinusoidal_motion");
      if (!(point.oscillation_period_s > 0.0)) {
        throw ScenarioError(context +
                            ".sinusoidal_motion.period_s must be positive");
      }
    }
    point.first_active_cycle = 0;
    point.last_active_cycle = scenario.cycles - 1;
    if (const auto active_cycles = object.find("active_cycles");
        active_cycles != object.end()) {
      const auto &range =
          as_array(active_cycles->second, context + ".active_cycles");
      if (range.size() != 2) {
        throw ScenarioError(context +
                            ".active_cycles must be [first, last] inclusive");
      }
      point.first_active_cycle = as_nonnegative_size(
          as_number(range[0], context + ".active_cycles[0]"),
          context + ".active_cycles[0]");
      point.last_active_cycle = as_nonnegative_size(
          as_number(range[1], context + ".active_cycles[1]"),
          context + ".active_cycles[1]");
      if (point.first_active_cycle > point.last_active_cycle ||
          point.last_active_cycle >= scenario.cycles) {
        throw ScenarioError(context +
                            ".active_cycles must be within the scenario and "
                            "ordered");
      }
    }
    if (!point_names.emplace(point.name, true).second) {
      throw ScenarioError("duplicate point name '" + point.name + "'");
    }

    const double duration_s =
        static_cast<double>(scenario.cycles - 1) * scenario.frame_period_s;
    if (point.final_position_global_m.has_value() &&
        norm(point_position_global(point, duration_s) -
             *point.final_position_global_m) > 0.1) {
      throw ScenarioError(
          context + ".final_position_global_m does not match its trajectory "
                    "at the final cycle");
    }
    scenario.points.push_back(std::move(point));
  }

  if (const auto guardrails = root_object.find("guardrails");
      guardrails != root_object.end()) {
    const auto &arrays = as_array(guardrails->second, "scenario.guardrails");
    for (std::size_t index = 0; index < arrays.size(); ++index) {
      const std::string context =
          "scenario.guardrails[" + std::to_string(index) + "]";
      const auto &object = as_object(arrays[index], context);
      const std::string name = string_member(object, "name", context);
      const double y_m = number_member(object, "y_global_m", context);
      const double x_start_m =
          number_member(object, "x_start_global_m", context);
      const double x_end_m = number_member(object, "x_end_global_m", context);
      const double spacing_m = number_member(object, "spacing_m", context);
      const double rcs_m2 = number_member(object, "rcs_m2", context);
      if (x_start_m > x_end_m || !(spacing_m > 0.0) || rcs_m2 < 0.0) {
        throw ScenarioError(context +
                            " requires x_start_m <= x_end_m, positive "
                            "spacing_m, and non-negative rcs_m2");
      }
      const double count_value =
          std::floor((x_end_m - x_start_m) / spacing_m) + 1.0;
      if (!std::isfinite(count_value) || count_value < 1.0 ||
          count_value > 1000000.0) {
        throw ScenarioError(context +
                            " generates an unsupported number of scatterers");
      }
      const std::size_t point_count = static_cast<std::size_t>(count_value);
      for (std::size_t point_index = 0; point_index < point_count;
           ++point_index) {
        PointSpec point;
        point.name = name + "_" + std::to_string(point_index + 1);
        point.kind = "guardrail";
        const double x_m =
            x_start_m + static_cast<double>(point_index) * spacing_m;
        point.initial_position_global_m = {x_m, y_m, 0.0};
        point.last_active_cycle = scenario.cycles - 1;
        point.rcs_m2 = rcs_m2;
        if (!point_names.emplace(point.name, true).second) {
          throw ScenarioError("duplicate point name '" + point.name + "'");
        }
        scenario.points.push_back(std::move(point));
      }
    }
  }

  if (scenario.points.empty()) {
    throw ScenarioError("scenario must define at least one target or "
                        "guardrail scatterer");
  }
  return scenario;
}

Scenario load_scenario_json(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw ScenarioError("cannot open scenario file '" + path.string() + "'");
  }
  const std::string json{std::istreambuf_iterator<char>(input),
                         std::istreambuf_iterator<char>()};
  if (input.bad()) {
    throw ScenarioError("failed while reading scenario file '" + path.string() +
                        "'");
  }
  return parse_scenario_json(json);
}

std::vector<ScenarioFrame> generate_scenario_frames(const Scenario &scenario) {
  if (scenario.cycles == 0 || !(scenario.frame_period_s > 0.0) ||
      scenario.points.empty()) {
    throw ScenarioError("cannot generate frames from an invalid scenario");
  }

  std::mt19937_64 random_engine(scenario.seed);
  constexpr double correlation = 0.8;
  const double innovation_sigma =
      scenario.rcs_jitter_sigma_db * std::sqrt(1.0 - correlation * correlation);
  std::normal_distribution<double> unit_jitter_noise;
  std::vector<double> jitter_db(scenario.points.size(), 0.0);
  std::vector<ScenarioFrame> frames;
  frames.reserve(scenario.cycles);

  for (std::size_t cycle = 0; cycle < scenario.cycles; ++cycle) {
    ScenarioFrame frame;
    frame.start_time_s = static_cast<double>(cycle) * scenario.frame_period_s;
    const Vec3 ego_position_global =
        scenario.ego_initial_position_global_m +
        scenario.ego_velocity_global_m_per_s * frame.start_time_s;
    frame.targets.reserve(scenario.points.size());
    frame.points.reserve(scenario.points.size());
    for (std::size_t point_index = 0; point_index < scenario.points.size();
         ++point_index) {
      const PointSpec &spec = scenario.points[point_index];
      const double innovation =
          innovation_sigma > 0.0
              ? innovation_sigma * unit_jitter_noise(random_engine)
              : 0.0;
      jitter_db[point_index] = std::clamp(
          correlation * jitter_db[point_index] + innovation,
          -scenario.rcs_jitter_limit_db, scenario.rcs_jitter_limit_db);
      const double rcs_m2 =
          spec.rcs_m2 * std::pow(10.0, jitter_db[point_index] / 10.0);
      const double time_s = frame.start_time_s;
      const Target target{point_position_global(spec, time_s) -
                              ego_position_global,
                          point_velocity_global(spec, time_s) -
                              scenario.ego_velocity_global_m_per_s,
                          rcs_m2};
      const bool active =
          cycle >= spec.first_active_cycle && cycle <= spec.last_active_cycle;
      frame.points.push_back({spec.name, spec.kind, target, active});
      if (active) {
        frame.targets.push_back(target);
      }
    }
    frames.push_back(std::move(frame));
  }
  return frames;
}

bool is_within_field_of_view(const Vec3 &position,
                             double field_of_view_deg) noexcept {
  if (!(field_of_view_deg > 0.0 && field_of_view_deg <= 180.0) ||
      !std::isfinite(position.x) || !std::isfinite(position.y)) {
    return false;
  }
  const double half_angle_rad = field_of_view_deg * std::numbers::pi / 360.0;
  return std::abs(std::atan2(position.y, position.x)) <= half_angle_rad;
}

std::vector<RadarDetection>
extract_radar_detections(const RangeDopplerResult &range_doppler,
                         std::size_t max_detections) {
  if (range_doppler.num_doppler != 0 &&
      range_doppler.num_range >
          std::numeric_limits<std::size_t>::max() / range_doppler.num_doppler) {
    throw std::invalid_argument("Range-Doppler result dimensions overflow");
  }
  const std::size_t expected_size =
      range_doppler.num_range * range_doppler.num_doppler;
  if (range_doppler.num_range == 0 || range_doppler.num_doppler == 0 ||
      range_doppler.range_axis_m.size() != range_doppler.num_range ||
      range_doppler.velocity_axis_m_per_s.size() != range_doppler.num_doppler ||
      range_doppler.power_w.size() != expected_size) {
    throw std::invalid_argument("Range-Doppler result dimensions are invalid");
  }
  if (max_detections == 0) {
    return {};
  }

  std::vector<double> sorted_power = range_doppler.power_w;
  const auto median = sorted_power.begin() +
                      static_cast<std::ptrdiff_t>(sorted_power.size() / 2);
  std::nth_element(sorted_power.begin(), median, sorted_power.end());
  const double threshold =
      std::max(*median * 20.0, std::numeric_limits<double>::min());

  struct Candidate {
    std::size_t range_index;
    std::size_t doppler_index;
    double power_w;
  };
  std::vector<Candidate> candidates;
  const auto power_at = [&](std::size_t range, std::size_t doppler) {
    return range_doppler.power_w[range * range_doppler.num_doppler + doppler];
  };
  for (std::size_t range = 0; range < range_doppler.num_range; ++range) {
    const std::size_t first_neighbor = range == 0 ? 0 : range - 1;
    const std::size_t last_neighbor =
        std::min(range + 1, range_doppler.num_range - 1);
    for (std::size_t doppler = 0; doppler < range_doppler.num_doppler;
         ++doppler) {
      const double power = power_at(range, doppler);
      if (!(power > threshold)) {
        continue;
      }
      bool local_maximum = true;
      for (std::size_t range_neighbor = first_neighbor;
           range_neighbor <= last_neighbor && local_maximum; ++range_neighbor) {
        for (int doppler_offset = -1; doppler_offset <= 1; ++doppler_offset) {
          if (range_neighbor == range && doppler_offset == 0) {
            continue;
          }
          const std::size_t neighbor_doppler =
              (doppler + range_doppler.num_doppler +
               static_cast<std::size_t>(
                   doppler_offset +
                   static_cast<int>(range_doppler.num_doppler))) %
              range_doppler.num_doppler;
          if (power_at(range_neighbor, neighbor_doppler) > power) {
            local_maximum = false;
            break;
          }
        }
      }
      if (local_maximum) {
        candidates.push_back({range, doppler, power});
      }
    }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &lhs, const Candidate &rhs) {
              return lhs.power_w > rhs.power_w;
            });
  std::vector<Candidate> selected;
  selected.reserve(std::min(max_detections, candidates.size()));
  for (const Candidate &candidate : candidates) {
    const bool overlaps_existing = std::any_of(
        selected.begin(), selected.end(), [&](const Candidate &existing) {
          const std::size_t doppler_distance =
              std::min((candidate.doppler_index + range_doppler.num_doppler -
                        existing.doppler_index) %
                           range_doppler.num_doppler,
                       (existing.doppler_index + range_doppler.num_doppler -
                        candidate.doppler_index) %
                           range_doppler.num_doppler);
          return std::abs(static_cast<std::ptrdiff_t>(candidate.range_index) -
                          static_cast<std::ptrdiff_t>(existing.range_index)) <=
                     2 &&
                 doppler_distance <= 2;
        });
    if (!overlaps_existing) {
      selected.push_back(candidate);
      if (selected.size() == max_detections) {
        break;
      }
    }
  }
  std::vector<RadarDetection> detections;
  detections.resize(selected.size());
  std::transform(
      selected.begin(), selected.end(), detections.begin(),
      [&](const Candidate &candidate) {
        return RadarDetection{
            range_doppler.range_axis_m[candidate.range_index],
            range_doppler.velocity_axis_m_per_s[candidate.doppler_index],
            candidate.power_w};
      });
  return detections;
}

std::vector<RadarDetection>
extract_radar_detections(const PointCloud &point_cloud,
                         std::size_t max_detections,
                         double field_of_view_deg) {
  if (max_detections == 0) {
    return {};
  }
  std::vector<std::size_t> indices(point_cloud.size());
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(indices.begin(), indices.end(),
            [&point_cloud](std::size_t lhs, std::size_t rhs) {
              return point_cloud[lhs].snr_db > point_cloud[rhs].snr_db;
            });

  std::vector<RadarDetection> detections;
  detections.reserve(std::min(max_detections, indices.size()));
  for (const std::size_t index : indices) {
    const PointCloudPoint &point = point_cloud[index];
    if (!is_within_field_of_view({point.y_m, point.x_m, point.z_m},
                                 field_of_view_deg)) {
      continue;
    }
    const double range_m =
        std::sqrt(point.x_m * point.x_m + point.y_m * point.y_m +
                  point.z_m * point.z_m);
    detections.push_back({range_m, point.velocity_m_per_s, 0.0,
                          point.y_m, point.x_m, point.z_m,
                          point.rcs_dbsm, point.snr_db});
    if (detections.size() == max_detections) {
      break;
    }
  }
  return detections;
}

bool write_point_cloud_svg(const std::filesystem::path &path,
                           const Scenario &scenario,
                           const std::vector<ScenarioFrame> &frames,
                           const RadarConfig &,
                           std::string &error) {
  if (frames.empty() || frames.size() != scenario.cycles ||
      frames.front().points.empty()) {
    error = "point-cloud visualization requires generated scenario frames";
    return false;
  }
  const std::size_t point_count = frames.front().points.size();
  const bool inconsistent_point_counts = std::any_of(
      frames.begin(), frames.end(), [point_count](const auto &frame) {
        return frame.points.size() != point_count;
      });
  if (inconsistent_point_counts) {
    error = "scenario frames have inconsistent point counts";
    return false;
  }
  const bool has_nci_spectrum = frames.front().nci_spectrum.has_value();
  const bool inconsistent_nci_spectra =
      std::any_of(frames.begin(), frames.end(), [has_nci_spectrum](const auto &frame) {
        return frame.nci_spectrum.has_value() != has_nci_spectrum;
      });
  if (inconsistent_nci_spectra) {
    error = "scenario frames have inconsistent NCI spectrum availability";
    return false;
  }
  double max_nci_db = -std::numeric_limits<double>::infinity();
  std::size_t nci_range_count = 0;
  std::size_t nci_doppler_count = 0;
  if (has_nci_spectrum) {
    const auto &first_spectrum = *frames.front().nci_spectrum;
    nci_range_count = first_spectrum.num_range;
    nci_doppler_count = first_spectrum.num_doppler;
    if (nci_range_count == 0 || nci_doppler_count == 0 ||
        nci_range_count >
            std::numeric_limits<std::size_t>::max() / nci_doppler_count) {
      error = "scenario NCI spectrum has invalid dimensions";
      return false;
    }
    const std::size_t nci_cell_count = nci_range_count * nci_doppler_count;
    for (const auto &frame : frames) {
      const auto &spectrum = *frame.nci_spectrum;
      if (spectrum.num_range != nci_range_count ||
          spectrum.num_doppler != nci_doppler_count ||
          spectrum.range_axis_m.size() != nci_range_count ||
          spectrum.velocity_axis_m_per_s.size() != nci_doppler_count ||
          spectrum.power_db.size() != nci_cell_count) {
        error = "scenario frames have incompatible NCI spectrum dimensions";
        return false;
      }
      if (std::any_of(spectrum.range_axis_m.begin(),
                      spectrum.range_axis_m.end(),
                      [](double value) { return !std::isfinite(value); }) ||
          std::any_of(spectrum.velocity_axis_m_per_s.begin(),
                      spectrum.velocity_axis_m_per_s.end(),
                      [](double value) { return !std::isfinite(value); }) ||
          std::any_of(spectrum.power_db.begin(), spectrum.power_db.end(),
                      [](double value) { return !std::isfinite(value); })) {
        error = "scenario NCI spectrum contains non-finite values";
        return false;
      }
      max_nci_db = std::max(
          max_nci_db,
          *std::max_element(spectrum.power_db.begin(), spectrum.power_db.end()));
    }
  }

  std::error_code filesystem_error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
    if (filesystem_error) {
      error = "cannot create output directory '" + path.parent_path().string() +
              "': " + filesystem_error.message();
      return false;
    }
  }
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    error = "cannot open point-cloud output file '" + path.string() + "'";
    return false;
  }
  output.imbue(std::locale::classic());
  output << std::fixed << std::setprecision(3);

  double min_x = 0.0;
  double max_x = 0.0;
  double min_y = 0.0;
  double max_y = 0.0;
  bool has_active_traffic = false;
  const auto visible = [&](const ScenarioPoint &point) {
    return point.active && is_within_field_of_view(point.target.position_m,
                                                   scenario.field_of_view_deg);
  };
  for (const auto &frame : frames) {
    for (const auto &point : frame.points) {
      if (visible(point) && point.kind != "guardrail") {
        min_x = std::min(min_x, point.target.position_m.x);
        max_x = std::max(max_x, point.target.position_m.x);
        min_y = std::min(min_y, point.target.position_m.y);
        max_y = std::max(max_y, point.target.position_m.y);
        has_active_traffic = true;
      }
    }
  }
  for (const auto &frame : frames) {
    for (const auto &point : frame.points) {
      if (visible(point) &&
          (point.kind == "guardrail" || !has_active_traffic)) {
        min_y = std::min(min_y, point.target.position_m.y);
        max_y = std::max(max_y, point.target.position_m.y);
        if (!has_active_traffic) {
          min_x = std::min(min_x, point.target.position_m.x);
          max_x = std::max(max_x, point.target.position_m.x);
        }
      }
    }
  }
  constexpr double ego_vehicle_length_m = 3.2;
  constexpr double ego_vehicle_width_m = 1.4;
  min_x = std::min(min_x, -ego_vehicle_length_m);
  min_y = std::min(min_y, -ego_vehicle_width_m / 2.0);
  max_y = std::max(max_y, ego_vehicle_width_m / 2.0);
  const double padding_x = std::max(5.0, (max_x - min_x) * 0.08);
  const double padding_y = std::max(2.0, (max_y - min_y) * 0.12);
  min_x -= padding_x;
  max_x += padding_x;
  min_y -= padding_y;
  max_y += padding_y;

  constexpr double width = 1600.0;
  constexpr double height = 520.0;
  constexpr double plot_top = 120.0;
  constexpr double margin = 88.0;
  constexpr double plot_width = 740.0;
  constexpr double plot_left = 72.0;
  const double scale = std::min((plot_width - 2.0 * margin) / (max_x - min_x),
                                (height - 2.0 * margin) / (max_y - min_y));
  const double used_width = (max_x - min_x) * scale;
  const double used_height = (max_y - min_y) * scale;
  const double offset_x = plot_left + (plot_width - used_width) / 2.0;
  const double offset_y = (height - used_height) / 2.0;
  const auto screen_x = [&](double x_m) {
    return offset_x + (x_m - min_x) * scale;
  };
  const auto screen_y = [&](double y_m) {
    return plot_top + height - offset_y - (y_m - min_y) * scale;
  };
  constexpr double nci_panel_left = 870.0;
  constexpr double nci_panel_top = 120.0;
  constexpr double nci_panel_width = 680.0;
  constexpr double nci_panel_height = 520.0;
  constexpr double nci_plot_left = 955.0;
  constexpr double nci_plot_top = 145.0;
  constexpr double nci_plot_width = 480.0;
  constexpr double nci_plot_height = 430.0;
  constexpr double nci_colorbar_left = 1470.0;
  constexpr double nci_colorbar_width = 18.0;
  constexpr double nci_dynamic_range_db = 50.0;
  const double nci_min_db = max_nci_db - nci_dynamic_range_db;
  std::vector<std::vector<std::uint8_t>> nci_frame_levels;
  if (has_nci_spectrum) {
    nci_frame_levels.reserve(frames.size());
    for (const auto &frame : frames) {
      std::vector<std::uint8_t> levels;
      levels.reserve(nci_range_count * nci_doppler_count);
      for (const double power_db : frame.nci_spectrum->power_db) {
        const double normalized =
            std::clamp((power_db - nci_min_db) / nci_dynamic_range_db, 0.0,
                       1.0);
        levels.push_back(static_cast<std::uint8_t>(
            std::lround(normalized * 255.0)));
      }
      nci_frame_levels.push_back(std::move(levels));
    }
  }

  output << R"(<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="750"
     viewBox="0 0 1600 750" role="img"
     aria-labelledby="svg-title svg-description"
     style="background:#182630">
<title id="svg-title">77 GHz FMCW radar scenario</title>
<desc id="svg-description">Ground-truth objects and measured radar point-cloud detections are overlaid in ego-relative X-Y coordinates.</desc>
<style>
.grid{stroke:#31434f;stroke-width:1}
.axis{stroke:#91a1ab;stroke-width:1.5}
.nci-grid{stroke:#eef3f6;stroke-width:1;opacity:.22}
.nci-tick{fill:#c1cbd2;font:12px sans-serif}
.nci-cell{shape-rendering:crispEdges}
.tick,.axis-label,.subtitle,.legend{fill:#c1cbd2;font:14px sans-serif}
.header{fill:#eef3f6;font:24px sans-serif;font-weight:bold}
.ego-vehicle{fill:#f4f1de;stroke:#182630;stroke-width:2}
.point{stroke:#101820;stroke-width:1.5}
.radar-detection{fill:#ff5d73;stroke:#fff1f2;stroke-width:1}
.control{cursor:pointer;user-select:none}
.control-bg{fill:#253743;stroke:#71818c;stroke-width:1}
.control-text{fill:#eef3f6;font:14px sans-serif}
.control:focus .control-bg{stroke:#5bc0eb;stroke-width:2}
.slider-hit{fill:transparent;pointer-events:all}
.slider-track{stroke:#71818c;stroke-width:4;stroke-linecap:round}
.slider-thumb{fill:#5bc0eb;stroke:#eef3f6;stroke-width:2;cursor:ew-resize}
</style>
<text class="header" x="72" y="32">77 GHz FMCW radar scenario</text>
<text class="subtitle" x="72" y="55">Global Cartesian; +x forward, +y right. FOV: )";
  output << scenario.field_of_view_deg;
  output << R"( degrees</text>
<circle cx="112" cy="80" r="6" fill="#5bc0eb"/><text class="legend" x="124" y="85">Car</text>
<circle cx="195" cy="80" r="6" fill="#f0a202"/><text class="legend" x="207" y="85">Truck</text>
<circle cx="300" cy="80" r="6" fill="#9bc53d"/><text class="legend" x="312" y="85">Pedestrian</text>
<circle cx="438" cy="80" r="6" fill="#a0a8b0"/><text class="legend" x="450" y="85">Guardrail</text>
<circle cx="564" cy="80" r="6" fill="#ff5d73"/><text class="legend" x="576" y="85">Radar point cloud</text>
<rect x="740" y="74" width="12" height="12" rx="1" fill="#f4f1de"/><text class="legend" x="760" y="85">Ego</text>
<g id="play-button" class="control" role="button" tabindex="0" aria-label="Pause">
<rect class="control-bg" x="72" y="668" width="88" height="34" rx="6"/>
<text id="play-label" class="control-text" x="116" y="690" text-anchor="middle">Pause</text>
</g>
<g id="previous-button" class="control" role="button" tabindex="0" aria-label="Previous cycle">
<rect class="control-bg" x="174" y="668" width="38" height="34" rx="6"/>
<text class="control-text" x="193" y="690" text-anchor="middle">&lt;</text>
</g>
<g id="next-button" class="control" role="button" tabindex="0" aria-label="Next cycle">
<rect class="control-bg" x="220" y="668" width="38" height="34" rx="6"/>
<text class="control-text" x="239" y="690" text-anchor="middle">&gt;</text>
</g>
<text id="cycle-readout" class="control-text" x="278" y="690">Cycle 1</text>
<g id="slider-control" class="control" role="slider" tabindex="0"
   aria-label="Scenario cycle" aria-valuemin="1" aria-valuemax=")";
  output << scenario.cycles;
  output << R"(" aria-valuenow="1">
<rect id="slider-hit" class="slider-hit" x="430" y="664" width="710" height="42" rx="8"/>
<line class="slider-track" x1="450" y1="685" x2="1120" y2="685"/>
<circle id="slider-thumb" class="slider-thumb" cx="450" cy="685" r="9"/>
</g>
)";
  output
      << "<text class=\"subtitle\" x=\"" << plot_left + plot_width / 2.0
      << "\" y=\"108\" text-anchor=\"middle\">Ground truth + radar point cloud "
         "(ego-relative X-Y)</text>\n"
      << "<text class=\"subtitle\" x=\"" << width - margin
      << "\" y=\"55\" text-anchor=\"end\">" << scenario.cycles << " cycles | "
      << scenario.frame_period_s * 1000.0 << " ms | ego "
      << scenario.ego_velocity_global_m_per_s.x << " m/s</text>\n"
      << "<rect x=\"" << plot_left << "\" y=\"" << plot_top << "\" width=\""
      << plot_width << "\" height=\"" << height << "\" fill=\"#182630\"/>\n"
      << "<defs><clipPath id=\"top-down-clip\"><rect x=\"" << plot_left
      << "\" y=\"" << plot_top << "\" width=\"" << plot_width << "\" height=\""
      << height << "\"/></clipPath><clipPath id=\"nci-clip\"><rect x=\""
      << nci_plot_left << "\" y=\"" << nci_plot_top << "\" width=\""
      << nci_plot_width << "\" height=\"" << nci_plot_height
      << "\"/></clipPath><linearGradient id=\"nci-color-scale\" x1=\"0\" "
         "y1=\"1\" x2=\"0\" y2=\"0\">"
         "<stop offset=\"0%\" stop-color=\"rgb(11,19,43)\"/>"
         "<stop offset=\"25%\" stop-color=\"rgb(28,114,147)\"/>"
         "<stop offset=\"50%\" stop-color=\"rgb(91,192,190)\"/>"
         "<stop offset=\"75%\" stop-color=\"rgb(244,211,94)\"/>"
         "<stop offset=\"100%\" stop-color=\"rgb(238,150,75)\"/>"
         "</linearGradient></defs>\n"
      << "<rect x=\"" << nci_panel_left << "\" y=\"" << nci_panel_top
      << "\" width=\"" << nci_panel_width << "\" height=\""
      << nci_panel_height << "\" fill=\"#182630\"/>\n"
      << "<text class=\"subtitle\" x=\""
      << nci_panel_left + nci_panel_width / 2.0
      << "\" y=\"108\" text-anchor=\"middle\">NCI Range-Doppler spectrum</text>\n"
      << "<text id=\"nci-cycle-readout\" class=\"nci-tick\" x=\""
      << nci_panel_left + nci_panel_width - 10.0
      << "\" y=\"137\" text-anchor=\"end\">Cycle 1</text>\n";
  if (has_nci_spectrum) {
    const double cell_width =
        nci_plot_width / static_cast<double>(nci_doppler_count);
    const double cell_height =
        nci_plot_height / static_cast<double>(nci_range_count);
    const auto &initial_levels = nci_frame_levels.front();
    output << "<g clip-path=\"url(#nci-clip)\">\n";
    for (std::size_t range = 0; range < nci_range_count; ++range) {
      for (std::size_t doppler = 0; doppler < nci_doppler_count; ++doppler) {
        const std::size_t index = range * nci_doppler_count + doppler;
        const double cell_x =
            nci_plot_left + static_cast<double>(doppler) * cell_width;
        const double cell_y =
            nci_plot_top +
            static_cast<double>(nci_range_count - 1 - range) * cell_height;
        output << "<rect class=\"nci-cell\" data-index=\"" << index
               << "\" x=\"" << cell_x << "\" y=\"" << cell_y
               << "\" width=\"" << cell_width + 0.02 << "\" height=\""
               << cell_height + 0.02 << "\" fill=\""
               << heatmap_color(initial_levels[index]) << "\"/>\n";
      }
    }
    output << "</g>\n";
    for (std::size_t step = 0; step <= 5; ++step) {
      const auto range_index = static_cast<std::size_t>(std::lround(
          static_cast<double>(step) *
          static_cast<double>(nci_range_count - 1) / 5.0));
      const double range_y =
          nci_plot_top +
          static_cast<double>(nci_range_count - 1 - range_index) * cell_height;
      output << "<line class=\"nci-grid\" x1=\"" << nci_plot_left
             << "\" y1=\"" << range_y << "\" x2=\""
             << nci_plot_left + nci_plot_width << "\" y2=\"" << range_y
             << "\"/><text class=\"nci-tick\" x=\"" << nci_plot_left - 10.0
             << "\" y=\"" << range_y + 4.0
             << "\" text-anchor=\"end\">"
             << frames.front().nci_spectrum->range_axis_m[range_index]
             << "</text>\n";

      const auto doppler_index = static_cast<std::size_t>(std::lround(
          static_cast<double>(step) *
          static_cast<double>(nci_doppler_count - 1) / 5.0));
      const double doppler_x =
          nci_plot_left +
          (static_cast<double>(doppler_index) + 0.5) * cell_width;
      output << "<line class=\"nci-grid\" x1=\"" << doppler_x
             << "\" y1=\"" << nci_plot_top << "\" x2=\"" << doppler_x
             << "\" y2=\"" << nci_plot_top + nci_plot_height
             << "\"/><text class=\"nci-tick\" x=\"" << doppler_x
             << "\" y=\"" << nci_plot_top + nci_plot_height + 20.0
             << "\" text-anchor=\"middle\">"
             << frames.front().nci_spectrum->velocity_axis_m_per_s[doppler_index]
             << "</text>\n";
    }
    output << "<rect x=\"" << nci_plot_left << "\" y=\"" << nci_plot_top
           << "\" width=\"" << nci_plot_width << "\" height=\""
           << nci_plot_height
           << "\" fill=\"none\" stroke=\"#71818c\"/>\n"
           << "<text class=\"axis-label\" x=\""
           << nci_plot_left + nci_plot_width / 2.0 << "\" y=\""
           << nci_plot_top + nci_plot_height + 48.0
           << "\" text-anchor=\"middle\">Radial velocity (m/s)</text>\n"
           << "<text class=\"axis-label\" transform=\"translate("
           << nci_panel_left + 24.0 << " "
           << nci_plot_top + nci_plot_height / 2.0
           << ") rotate(-90)\" text-anchor=\"middle\">Range (m)</text>\n"
           << "<rect x=\"" << nci_colorbar_left << "\" y=\"" << nci_plot_top
           << "\" width=\"" << nci_colorbar_width << "\" height=\""
           << nci_plot_height
           << "\" fill=\"url(#nci-color-scale)\"/>\n"
           << "<text class=\"nci-tick\" x=\""
           << nci_colorbar_left + nci_colorbar_width + 6.0 << "\" y=\""
           << nci_plot_top + 4.0 << "\">0 dB</text>\n"
           << "<text class=\"nci-tick\" x=\""
           << nci_colorbar_left + nci_colorbar_width + 6.0 << "\" y=\""
           << nci_plot_top + nci_plot_height / 2.0
           << "\">-25 dB</text>\n"
           << "<text class=\"nci-tick\" x=\""
           << nci_colorbar_left + nci_colorbar_width + 6.0 << "\" y=\""
           << nci_plot_top + nci_plot_height
           << "\">-50 dB</text>\n";
  } else {
    output << "<text class=\"subtitle\" x=\""
           << nci_panel_left + nci_panel_width / 2.0 << "\" y=\"380\" "
           << "text-anchor=\"middle\">NCI spectrum unavailable</text>\n";
  }
  constexpr std::size_t grid_steps = 6;
  std::vector<double> x_ticks;
  std::vector<double> y_ticks;
  for (std::size_t step = 0; step <= grid_steps; ++step) {
    x_ticks.push_back(min_x + (max_x - min_x) *
                                  static_cast<double>(step) / grid_steps);
    y_ticks.push_back(min_y + (max_y - min_y) *
                                  static_cast<double>(step) / grid_steps);
  }
  const auto include_zero_tick = [](std::vector<double> &ticks) {
    const auto zero_tick = std::find_if(
        ticks.begin(), ticks.end(),
        [](double tick) { return std::abs(tick) < 1e-9; });
    if (zero_tick == ticks.end()) {
      ticks.push_back(0.0);
    } else {
      *zero_tick = 0.0;
    }
    std::sort(ticks.begin(), ticks.end());
    ticks.erase(std::unique(ticks.begin(), ticks.end()), ticks.end());
  };
  include_zero_tick(x_ticks);
  include_zero_tick(y_ticks);
  for (const double x_m : x_ticks) {
    const double x_pixel = screen_x(x_m);
    if (x_m != 0.0) {
      output << "<line class=\"grid\" x1=\"" << x_pixel << "\" y1=\""
             << plot_top + offset_y << "\" x2=\"" << x_pixel << "\" y2=\""
             << plot_top + height - offset_y << "\"/>";
    }
    output << "<text class=\"tick\" x=\"" << x_pixel << "\" y=\""
           << plot_top + height - offset_y + 22.0
           << "\" text-anchor=\"middle\">" << x_m << "</text>\n";
  }
  for (const double y_m : y_ticks) {
    const double y_pixel = screen_y(y_m);
    if (y_m != 0.0) {
      output << "<line class=\"grid\" x1=\"" << plot_left << "\" y1=\""
             << y_pixel << "\" x2=\"" << plot_left + plot_width
             << "\" y2=\"" << y_pixel << "\"/>";
    }
    output << "<text class=\"tick\" x=\"" << offset_x - 12.0 << "\" y=\""
           << y_pixel + 5.0 << "\" text-anchor=\"end\">" << y_m
           << "</text>\n";
  }
  output << "<text class=\"axis-label\" x=\"" << plot_left + plot_width / 2.0
         << "\" y=\"" << plot_top + height - 14.0
         << "\" text-anchor=\"middle\">Ego-relative forward x (m)</text>\n"
         << "<text class=\"axis-label\" transform=\"translate(20 "
         << plot_top + height / 2.0
         << ") rotate(-90)\" text-anchor=\"middle\">Ego-relative lateral y (m) "
            "(positive to the right)</text>\n";

  const double last_time_s =
      static_cast<double>(scenario.cycles - 1) * scenario.frame_period_s;
  const auto rcs_radius = [](double rcs_m2) {
    return 3.0 + std::min(6.0, 0.7 * std::sqrt(std::max(0.0, rcs_m2)));
  };
  constexpr double target_vehicle_length_m = 4.2;
  constexpr double target_vehicle_width_m = 1.8;
  constexpr double pedestrian_radius_px = 6.0;
  const auto is_vehicle = [](std::string_view kind) {
    return kind == "car" || kind == "truck";
  };
  const auto point_radius = [&](const ScenarioPoint &point) {
    return point.kind == "pedestrian" ? pedestrian_radius_px
                                      : rcs_radius(point.target.rcs_m2);
  };
  output << "<g clip-path=\"url(#top-down-clip)\">\n";
  output << "<rect class=\"ego-vehicle\" x=\""
         << screen_x(-ego_vehicle_length_m) << "\" y=\""
         << screen_y(ego_vehicle_width_m / 2.0) << "\" width=\""
         << screen_x(0.0) - screen_x(-ego_vehicle_length_m)
         << "\" height=\""
         << screen_y(-ego_vehicle_width_m / 2.0) -
                screen_y(ego_vehicle_width_m / 2.0)
         << "\" rx=\"2\"><title>Ego vehicle; front bumper at (0, 0), heading "
            "+x</title></rect>\n";
  for (std::size_t point_index = 0; point_index < point_count; ++point_index) {
    const auto &first_point = frames.front().points[point_index];
    if (is_vehicle(first_point.kind)) {
      output << "<rect class=\"point vehicle-point\" fill=\""
             << point_color(first_point.kind) << "\" x=\""
             << screen_x(first_point.target.position_m.x -
                         target_vehicle_length_m / 2.0)
             << "\" y=\""
             << screen_y(first_point.target.position_m.y +
                         target_vehicle_width_m / 2.0)
             << "\" width=\""
             << screen_x(first_point.target.position_m.x +
                         target_vehicle_length_m / 2.0) -
                    screen_x(first_point.target.position_m.x -
                              target_vehicle_length_m / 2.0)
             << "\" height=\""
             << screen_y(first_point.target.position_m.y -
                         target_vehicle_width_m / 2.0) -
                    screen_y(first_point.target.position_m.y +
                              target_vehicle_width_m / 2.0)
             << "\" rx=\"2\" opacity=\"" << (visible(first_point) ? 0.9 : 0.0)
             << "\"><title>";
    } else {
      output << "<circle class=\"point\" fill=\""
             << point_color(first_point.kind) << "\" cx=\""
             << screen_x(first_point.target.position_m.x) << "\" cy=\""
             << screen_y(first_point.target.position_m.y) << "\" r=\""
             << point_radius(first_point) << "\" opacity=\""
             << (visible(first_point) ? 0.9 : 0.0) << "\"><title>";
    }
    output << xml_escape(first_point.name) << " - "
           << xml_escape(first_point.kind) << ", RCS "
           << first_point.target.rcs_m2 << " m^2</title>";
    if (frames.size() > 1) {
      const auto write_animation = [&](std::string_view attribute,
                                       const auto &value_at_frame) {
        output << "<animate attributeName=\"" << attribute << "\" values=\"";
        for (std::size_t frame_index = 0; frame_index < frames.size();
             ++frame_index) {
          if (frame_index != 0) {
            output << ';';
          }
          output << value_at_frame(frames[frame_index].points[point_index]);
        }
        output << "\" keyTimes=\"";
        for (std::size_t frame_index = 0; frame_index < frames.size();
             ++frame_index) {
          if (frame_index != 0) {
            output << ';';
          }
          output << static_cast<double>(frame_index) /
                        static_cast<double>(frames.size() - 1);
        }
        output << "\" dur=\"" << last_time_s
               << "s\" calcMode=\"linear\" fill=\"freeze\"/>\n";
      };
      if (is_vehicle(first_point.kind)) {
        write_animation("x", [&](const ScenarioPoint &point) {
          return screen_x(point.target.position_m.x -
                          target_vehicle_length_m / 2.0);
        });
        write_animation("y", [&](const ScenarioPoint &point) {
          return screen_y(point.target.position_m.y +
                          target_vehicle_width_m / 2.0);
        });
      } else {
        write_animation("cx", [&](const ScenarioPoint &point) {
          return screen_x(point.target.position_m.x);
        });
        write_animation("cy", [&](const ScenarioPoint &point) {
          return screen_y(point.target.position_m.y);
        });
        write_animation("r", [&](const ScenarioPoint &point) {
          return point_radius(point);
        });
      }
      write_animation("opacity", [&](const ScenarioPoint &point) {
        return visible(point) ? 0.9 : 0.0;
      });
    } else {
      output << '\n';
    }
    output << (is_vehicle(first_point.kind) ? "</rect>\n" : "</circle>\n");
  }
  output << "</g>\n";

  const auto most_detections = std::max_element(
      frames.begin(), frames.end(),
      [](const ScenarioFrame &lhs, const ScenarioFrame &rhs) {
        return lhs.radar_detections.size() < rhs.radar_detections.size();
      });
  const std::size_t max_detection_count =
      most_detections->radar_detections.size();
  output << "<g clip-path=\"url(#top-down-clip)\">\n";
  for (std::size_t detection_index = 0; detection_index < max_detection_count;
       ++detection_index) {
    const auto detection_at =
        [&](const ScenarioFrame &frame) -> const RadarDetection * {
      return detection_index < frame.radar_detections.size()
                 ? &frame.radar_detections[detection_index]
                 : nullptr;
    };
    const RadarDetection *first_detection = detection_at(frames.front());
    const double first_velocity =
        first_detection == nullptr ? 0.0
                                   : first_detection->radial_velocity_m_per_s;
    const double first_x =
        first_detection == nullptr ? 0.0 : first_detection->x_m;
    const double first_y =
        first_detection == nullptr ? 0.0 : first_detection->y_m;
    const double first_z =
        first_detection == nullptr ? 0.0 : first_detection->z_m;
    const double first_snr =
        first_detection == nullptr ? 0.0 : first_detection->snr_db;
    output << "<circle class=\"radar-detection\" cx=\""
           << screen_x(first_x) << "\" cy=\""
           << screen_y(first_y) << "\" r=\"4\" opacity=\""
           << (first_detection == nullptr ? 0.0 : 0.9)
           << "\"><title>Measured point (" << first_x << ", " << first_y
           << ", " << first_z << ") m, radial velocity " << first_velocity
           << " m/s, SNR " << first_snr << " dB</title>";
    if (frames.size() > 1) {
      const auto write_detection_animation = [&](std::string_view attribute,
                                                 const auto &value_at_frame) {
        output << "<animate attributeName=\"" << attribute << "\" values=\"";
        for (std::size_t frame_index = 0; frame_index < frames.size();
             ++frame_index) {
          if (frame_index != 0) {
            output << ';';
          }
          output << value_at_frame(frames[frame_index]);
        }
        output << "\" keyTimes=\"";
        for (std::size_t frame_index = 0; frame_index < frames.size();
             ++frame_index) {
          if (frame_index != 0) {
            output << ';';
          }
          output << static_cast<double>(frame_index) /
                        static_cast<double>(frames.size() - 1);
        }
        output << "\" dur=\"" << last_time_s
               << "s\" calcMode=\"discrete\" fill=\"freeze\"/>\n";
      };
      write_detection_animation("cx", [&](const ScenarioFrame &frame) {
        const auto *const detection = detection_at(frame);
        return screen_x(detection == nullptr ? 0.0 : detection->x_m);
      });
      write_detection_animation("cy", [&](const ScenarioFrame &frame) {
        const auto *const detection = detection_at(frame);
        return screen_y(detection == nullptr ? 0.0 : detection->y_m);
      });
      write_detection_animation("opacity", [&](const ScenarioFrame &frame) {
        return detection_at(frame) == nullptr ? 0.0 : 0.9;
      });
    } else {
      output << '\n';
    }
    output << "</circle>\n";
  }
  output << "</g>\n";
  output << "<script type=\"application/ecmascript\"><![CDATA[\n"
         << "const svg = document.documentElement;\n"
         << "const cycleCount = " << scenario.cycles << ";\n"
         << "const framePeriodSeconds = " << scenario.frame_period_s << ";\n"
         << "const totalDuration = " << last_time_s << ";\n"
         << "const nciFrameData = [\n";
  for (const auto &levels : nci_frame_levels) {
    output << '"' << base64_encode(levels) << "\",\n";
  }
  output << R"JS(];
const nciCells = Array.from(document.querySelectorAll(".nci-cell"));
const nciColorStops = [
  [0, 11, 19, 43],
  [64, 28, 114, 147],
  [128, 91, 192, 190],
  [192, 244, 211, 94],
  [255, 238, 150, 75]
];
let displayedNciCycle = -1;

function nciColor(level) {
  let upperIndex = 1;
  while (upperIndex < nciColorStops.length - 1 &&
         level > nciColorStops[upperIndex][0]) {
    ++upperIndex;
  }
  const lower = nciColorStops[upperIndex - 1];
  const upper = nciColorStops[upperIndex];
  const fraction = (level - lower[0]) / (upper[0] - lower[0]);
  const channels = [1, 2, 3].map(channel =>
    Math.round(lower[channel] + fraction * (upper[channel] - lower[channel])));
  return "rgb(" + channels.join(",") + ")";
}

function updateNciHeatmap() {
  if (nciFrameData.length === 0) return;
  const encoded = nciFrameData[currentCycle];
  if (encoded === undefined) {
    throw new Error("NCI heatmap frame is missing");
  }
  const levels = atob(encoded);
  if (levels.length !== nciCells.length) {
    throw new Error("NCI heatmap data does not match the rendered cells");
  }
  for (let index = 0; index < nciCells.length; ++index) {
    nciCells[index].setAttribute("fill", nciColor(levels.charCodeAt(index)));
  }
  document.getElementById("nci-cycle-readout").textContent =
    "Cycle " + (currentCycle + 1);
}

const sliderStart = 450;
const sliderEnd = 1120;
const playButton = document.getElementById("play-button");
const playLabel = document.getElementById("play-label");
const previousButton = document.getElementById("previous-button");
const nextButton = document.getElementById("next-button");
const slider = document.getElementById("slider-control");
const sliderThumb = document.getElementById("slider-thumb");
const cycleReadout = document.getElementById("cycle-readout");
let currentCycle = 0;
let playing = true;
let dragging = false;

function clampCycle(cycle) {
  return Math.max(0, Math.min(cycleCount - 1, cycle));
}

function updateControls() {
  const fraction = cycleCount > 1 ? currentCycle / (cycleCount - 1) : 0;
  sliderThumb.setAttribute("cx", sliderStart + fraction * (sliderEnd - sliderStart));
  cycleReadout.textContent =
    "Cycle " + (currentCycle + 1) + " / " + cycleCount +
    "  |  t = " + Math.round(currentCycle * framePeriodSeconds * 1000) + " ms";
  slider.setAttribute("aria-valuenow", currentCycle + 1);
  slider.setAttribute("aria-valuemax", cycleCount);
  slider.setAttribute("aria-valuetext", "Cycle " + (currentCycle + 1));
  playLabel.textContent = playing ? "Pause" : "Play";
  playButton.setAttribute("aria-label", playing ? "Pause" : "Play");
  if (displayedNciCycle !== currentCycle) {
    updateNciHeatmap();
    displayedNciCycle = currentCycle;
  }
}

function setCycle(cycle) {
  currentCycle = clampCycle(cycle);
  playing = false;
  svg.pauseAnimations();
  svg.setCurrentTime(currentCycle * framePeriodSeconds);
  updateControls();
}

function togglePlayback() {
  if (playing) {
    const time = Math.min(svg.getCurrentTime(), totalDuration);
    currentCycle = clampCycle(Math.round(time / framePeriodSeconds));
    svg.pauseAnimations();
    playing = false;
  } else if (totalDuration > 0) {
    if (svg.getCurrentTime() >= totalDuration) {
      svg.setCurrentTime(0);
      currentCycle = 0;
    }
    svg.unpauseAnimations();
    playing = true;
  }
  updateControls();
}

function seekFromPointer(event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const localPoint = point.matrixTransform(svg.getScreenCTM().inverse());
  const fraction = Math.max(0, Math.min(1,
    (localPoint.x - sliderStart) / (sliderEnd - sliderStart)));
  setCycle(Math.round(fraction * (cycleCount - 1)));
}

playButton.addEventListener("click", togglePlayback);
playButton.addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    togglePlayback();
  }
});
previousButton.addEventListener("click", () => setCycle(currentCycle - 1));
nextButton.addEventListener("click", () => setCycle(currentCycle + 1));
previousButton.addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    setCycle(currentCycle - 1);
  }
});
nextButton.addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    setCycle(currentCycle + 1);
  }
});
slider.addEventListener("pointerdown", event => {
  dragging = true;
  slider.setPointerCapture(event.pointerId);
  seekFromPointer(event);
});
slider.addEventListener("pointermove", event => {
  if (dragging) seekFromPointer(event);
});
slider.addEventListener("pointerup", event => {
  dragging = false;
  slider.releasePointerCapture(event.pointerId);
});
slider.addEventListener("pointercancel", () => {
  dragging = false;
});
slider.addEventListener("keydown", event => {
  if (event.key === "ArrowRight") setCycle(currentCycle + 1);
  else if (event.key === "ArrowLeft") setCycle(currentCycle - 1);
  else if (event.key === "Home") setCycle(0);
  else if (event.key === "End") setCycle(cycleCount - 1);
  else return;
  event.preventDefault();
});

function animationTick() {
  if (playing && totalDuration > 0) {
    const time = Math.min(svg.getCurrentTime(), totalDuration);
    currentCycle = clampCycle(Math.round(time / framePeriodSeconds));
    if (time >= totalDuration) {
      currentCycle = cycleCount - 1;
      svg.pauseAnimations();
      playing = false;
    }
    updateControls();
  } else if (cycleCount === 1 && playing) {
    playing = false;
    updateControls();
  }
  requestAnimationFrame(animationTick);
}

updateControls();
requestAnimationFrame(animationTick);
]]></script>
</svg>
)JS";
  output.close();
  if (!output) {
    error =
        "failed while writing point-cloud output file '" + path.string() + "'";
    return false;
  }
  error.clear();
  return true;
}

} // namespace radarsim::demo
