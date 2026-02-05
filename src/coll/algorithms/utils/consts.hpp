#pragma once

#include <cstddef>

constexpr size_t MAX_RANKS_PER_CARD = 2;
constexpr size_t MAX_RANKS_PER_PLANE = 8;


constexpr size_t MAX_TILES = MAX_RANKS_PER_CARD;
constexpr size_t MAX_GPUS = MAX_RANKS_PER_PLANE;
constexpr size_t MAX_NODE_RANKS = MAX_RANKS_PER_CARD * MAX_RANKS_PER_PLANE;
