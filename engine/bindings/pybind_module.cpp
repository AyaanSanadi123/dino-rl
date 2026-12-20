#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <vector>
#include "dino_engine.hpp"

namespace py = pybind11;

namespace {

py::array_t<float> make_obs_array(const dino::DinoState& state) {
    py::array_t<float> obs(dino::OBS_DIM);
    dino::extract_obs(state, obs.mutable_data());
    return obs;
}

} // namespace

PYBIND11_MODULE(dino_cpp, m) {
    m.doc() = "Unified C++17 Dino game engine and state feeding the Actor-Critic RL model";

    // Engine & layout constants (single source of truth shared with Python)
    m.attr("SCREEN_WIDTH")      = dino::SCREEN_WIDTH;
    m.attr("SCREEN_HEIGHT")     = dino::SCREEN_HEIGHT;
    m.attr("GROUND_Y")          = dino::GROUND_Y;
    m.attr("PLAYER_X")          = dino::PLAYER_X;
    m.attr("PLAYER_W")          = dino::PLAYER_W;
    m.attr("PLAYER_H_STAND")    = dino::PLAYER_H_STAND;
    m.attr("PLAYER_H_DUCK")     = dino::PLAYER_H_DUCK;
    m.attr("INITIAL_SPEED")     = dino::INITIAL_SPEED;
    m.attr("MAX_SPEED")         = dino::MAX_SPEED;
    m.attr("MAX_OBSTACLES")     = dino::MAX_OBSTACLES;
    m.attr("NUM_ACTIONS")       = dino::NUM_ACTIONS;
    m.attr("OBS_DIM")           = dino::OBS_DIM;
    m.attr("DEFAULT_MAX_TICKS") = dino::DEFAULT_MAX_TICKS;

    m.attr("ACTION_RUN")        = static_cast<int>(dino::ACTION_RUN);
    m.attr("ACTION_JUMP")       = static_cast<int>(dino::ACTION_JUMP);
    m.attr("ACTION_DUCK")       = static_cast<int>(dino::ACTION_DUCK);

    py::class_<dino::Obstacle>(m, "Obstacle")
        .def(py::init<>())
        .def_readwrite("x", &dino::Obstacle::x)
        .def_readwrite("y", &dino::Obstacle::y)
        .def_readwrite("width", &dino::Obstacle::width)
        .def_readwrite("height", &dino::Obstacle::height)
        .def_readwrite("is_danger", &dino::Obstacle::is_danger);

    py::class_<dino::DinoState>(m, "DinoState")
        .def(py::init([]() {
            dino::DinoState s{};
            dino::reset(s, 1u);
            return s;
        }))
        .def_readwrite("player_y", &dino::DinoState::player_y)
        .def_readwrite("player_vy", &dino::DinoState::player_vy)
        .def_readwrite("is_ducking", &dino::DinoState::is_ducking)
        .def_readwrite("game_speed", &dino::DinoState::game_speed)
        .def_readwrite("score", &dino::DinoState::score)
        .def_readwrite("ticks_alive", &dino::DinoState::ticks_alive)
        .def_property_readonly("obstacles", [](const dino::DinoState& s) {
            std::vector<dino::Obstacle> out;
            out.reserve(s.obstacles.count);
            for (int i = 0; i < s.obstacles.count; ++i) {
                out.push_back(*dino::queue_get_const(&s.obstacles, i));
            }
            return out;
        });

    m.def(
        "reset",
        [](dino::DinoState& state, uint32_t seed) {
            dino::reset(state, seed);
            return make_obs_array(state);
        },
        py::arg("state"),
        py::arg("seed") = 1u,
        "Reset DinoState in-place and return the initial 24-float observation vector"
    );

    m.def(
        "step",
        [](dino::DinoState& state, int action, int max_ticks) {
            const dino::StepResult res = dino::step(state, action, max_ticks);
            return py::make_tuple(make_obs_array(state), res.reward, res.terminated, res.truncated);
        },
        py::arg("state"),
        py::arg("action"),
        py::arg("max_ticks") = dino::DEFAULT_MAX_TICKS,
        "Advance DinoState by 1 tick and return (obs, reward, terminated, truncated)"
    );

    m.def(
        "get_obs",
        &make_obs_array,
        py::arg("state"),
        "Extract the normalized 24-float observation vector from DinoState"
    );
}
