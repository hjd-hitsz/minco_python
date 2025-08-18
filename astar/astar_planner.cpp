#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // For automatic conversion of STL containers

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

// Define node structure
struct Node {
	int x, y, z;                   // Grid indices
	double g, h;                   // g: Cost from start to this node; h: Heuristic cost
	std::shared_ptr<Node> parent;  // Use smart pointer to manage memory

	Node(int _x, int _y, int _z, double _g, double _h,
	     std::shared_ptr<Node> _parent = nullptr)
	    : x(_x), y(_y), z(_z), g(_g), h(_h), parent(_parent)
	{
	}

	double getF() const { return g + h; }

	// For comparison in std::priority_queue
	struct Compare {
		bool operator()(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) const
		{
			return a->getF() > b->getF();
		}
	};

	// For hash table key
	struct Hash {
		std::size_t operator()(const Node& node) const
		{
			return std::hash<int>()(node.x) ^ (std::hash<int>()(node.y) << 1) ^
			       (std::hash<int>()(node.z) << 2);
		}
	};

	// For hash table equality comparison
	struct Equal {
		bool operator()(const Node& a, const Node& b) const
		{
			return a.x == b.x && a.y == b.y && a.z == b.z;
		}
	};
};

// Heuristic function (Euclidean distance)
double heuristic(int x1, int y1, int z1, int x2, int y2, int z2)
{
	return std::sqrt(std::pow(x1 - x2, 2) + std::pow(y1 - y2, 2) + std::pow(z1 - z2, 2));
}

// Check if coordinates are within map bounds
bool isInBounds(int x, int y, int z, int size_x, int size_y, int size_z)
{
	return x >= 0 && x < size_x && y >= 0 && y < size_y && z >= 0 && z < size_z;
}

// Check if the point is an obstacle
bool isObstacle(int x, int y, int z,
                const std::vector<std::vector<std::vector<double>>>& esdf_map,
                double safety_radius)
{
	return esdf_map[x][y][z] <= safety_radius;
}

/**
 * @brief Perform A* global path planning on a 3D ESDF map
 * @param start_world Start point in world coordinates [x, y, z]
 * @param goal_world Goal point in world coordinates [x, y, z]
 * @param esdf_map_nested 3D ESDF map values converted from PyTorch Tensor
 * @param origin Map origin in world coordinates [x, y, z]
 * @param resolution Map resolution (m/voxel)
 * @param safety_radius Robot safety radius (m). Path points will have ESDF distance
 * greater than this value from obstacles.
 * @param max_iterations Maximum number of iterations to prevent infinite loops
 * @return std::vector<std::vector<double>> Path points from start to goal (world
 * coordinates)
 */
std::vector<std::vector<double>> astar3d_global_planning(
    const std::vector<double>& start_world, const std::vector<double>& goal_world,
    const std::vector<std::vector<std::vector<double>>>& esdf_map_nested,
    const std::vector<double>& origin, double resolution, double safety_radius,
    int max_iterations = 100000)
{
	// --- 1. Parameter validation and data preparation ---
	if (start_world.size() != 3 || goal_world.size() != 3 || origin.size() != 3) {
		throw std::invalid_argument("Start, goal, and origin must be 3D points.");
	}
	if (esdf_map_nested.empty() || esdf_map_nested[0].empty() ||
	    esdf_map_nested[0][0].empty()) {
		throw std::invalid_argument("ESDF map cannot be empty.");
	}
	if (resolution <= 0) {
		throw std::invalid_argument("Resolution must be positive.");
	}
	if (safety_radius < 0) {
		throw std::invalid_argument("Safety radius must be non-negative.");
	}

	const int size_x = esdf_map_nested.size();
	const int size_y = esdf_map_nested[0].size();
	const int size_z = esdf_map_nested[0][0].size();

	// --- 2. Coordinate conversion: world coordinates -> grid indices ---
	auto point_to_index = [&](const std::vector<double>& point) {
		int ix = static_cast<int>(std::floor((point[0] - origin[0]) / resolution));
		int iy = static_cast<int>(std::floor((point[1] - origin[1]) / resolution));
		int iz = static_cast<int>(std::floor((point[2] - origin[2]) / resolution));
		return std::make_tuple(ix, iy, iz);
	};

	auto [start_x, start_y, start_z] = point_to_index(start_world);
	auto [goal_x, goal_y, goal_z] = point_to_index(goal_world);

	// Check if start and goal are within map bounds
	if (!isInBounds(start_x, start_y, start_z, size_x, size_y, size_z)) {
		throw std::invalid_argument("Start point is outside the map bounds.");
	}
	if (!isInBounds(goal_x, goal_y, goal_z, size_x, size_y, size_z)) {
		throw std::invalid_argument("Goal point is outside the map bounds.");
	}

	// Check if start and goal are in collision (obstacle)
	if (isObstacle(start_x, start_y, start_z, esdf_map_nested, safety_radius)) {
		throw std::invalid_argument("Start point is in collision.");
	}
	if (isObstacle(goal_x, goal_y, goal_z, esdf_map_nested, safety_radius)) {
		throw std::invalid_argument("Goal point is in collision.");
	}

	// --- 3. A* algorithm initialization ---
	std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>,
	                    Node::Compare>
	    open_set;
	std::unordered_set<Node, Node::Hash, Node::Equal> closed_set;
	std::unordered_map<Node, double, Node::Hash, Node::Equal> g_cost_map;  // 跟踪最小g值

	auto start_node = std::make_shared<Node>(
	    start_x, start_y, start_z, 0.0,
	    heuristic(start_x, start_y, start_z, goal_x, goal_y, goal_z));

	open_set.push(start_node);
	g_cost_map[*start_node] = 0.0;

	// Define neighbor search directions (26 directions: 6 faces + 12 edges + 8 corners)
	const std::vector<std::tuple<int, int, int>> directions = {
	    {1, 0, 0},   {-1, 0, 0},  {0, 1, 0},  {0, -1, 0},  {0, 0, 1},  {0, 0, -1},
	    {1, 1, 0},   {1, -1, 0},  {-1, 1, 0}, {-1, -1, 0}, {1, 0, 1},  {1, 0, -1},
	    {-1, 0, 1},  {-1, 0, -1}, {0, 1, 1},  {0, 1, -1},  {0, -1, 1}, {0, -1, -1},
	    {1, 1, 1},   {1, 1, -1},  {1, -1, 1}, {1, -1, -1}, {-1, 1, 1}, {-1, 1, -1},
	    {-1, -1, 1}, {-1, -1, -1}};

	std::shared_ptr<Node> goal_node_ptr = nullptr;
	int iterations = 0;

	// --- 4. A* main loop ---
	while (!open_set.empty() && iterations < max_iterations) {
		iterations++;

		auto current_node = open_set.top();
		open_set.pop();

		// Use Node object as key to check closed_set
		Node current_key(current_node->x, current_node->y, current_node->z, 0, 0);
		if (closed_set.find(current_key) != closed_set.end()) {
			continue;
		}
		closed_set.insert(current_key);

		// Check if goal is reached
		if (current_node->x == goal_x && current_node->y == goal_y &&
		    current_node->z == goal_z) {
			goal_node_ptr = current_node;
			break;
		}

		// Explore neighbors
		for (const auto& [dx, dy, dz] : directions) {
			int nx = current_node->x + dx;
			int ny = current_node->y + dy;
			int nz = current_node->z + dz;

			// Check bounds
			if (!isInBounds(nx, ny, nz, size_x, size_y, size_z)) {
				continue;
			}

			Node neighbor_key(nx, ny, nz, 0, 0);
			// Check if already in closed set
			if (closed_set.find(neighbor_key) != closed_set.end()) {
				continue;
			}

			// Check if obstacle
			if (isObstacle(nx, ny, nz, esdf_map_nested, safety_radius)) {
				continue;
			}

			// Calculate movement cost (considering actual distance for diagonal moves)
			double move_cost = std::sqrt(dx * dx + dy * dy + dz * dz);
			double new_g = current_node->g + move_cost;

			// Check if a better path is found
			auto it = g_cost_map.find(neighbor_key);
			if (it != g_cost_map.end() && new_g >= it->second) {
				continue;
			}

			double new_h = heuristic(nx, ny, nz, goal_x, goal_y, goal_z);
			auto neighbor = std::make_shared<Node>(nx, ny, nz, new_g, new_h, current_node);

			open_set.push(neighbor);
			g_cost_map[neighbor_key] = new_g;
		}
	}

	// --- 5. Path backtracking ---
	std::vector<std::vector<double>> path;
	if (goal_node_ptr) {
		auto current = goal_node_ptr;
		while (current != nullptr) {
			// Grid index -> world coordinates (grid center)
			double world_x = origin[0] + (static_cast<double>(current->x) + 0.5) * resolution;
			double world_y = origin[1] + (static_cast<double>(current->y) + 0.5) * resolution;
			double world_z = origin[2] + (static_cast<double>(current->z) + 0.5) * resolution;
			path.push_back({world_x, world_y, world_z});
			current = current->parent;
		}
		std::reverse(path.begin(), path.end());
	} else {
		if (iterations >= max_iterations) {
			throw std::runtime_error("A* search exceeded maximum iterations. No path found.");
		} else {
			throw std::runtime_error("No path found from start to goal.");
		}
	}

	return path;
}

// Simplified version: A* planner using only 6-direction neighbors
std::vector<std::vector<double>> astar3d_global_planning_simple(
    const std::vector<double>& start_world, const std::vector<double>& goal_world,
    const std::vector<std::vector<std::vector<double>>>& esdf_map_nested,
    const std::vector<double>& origin, double resolution, double safety_radius,
    int max_iterations = 50000)
{
	// Parameter validation (same as above)
	if (start_world.size() != 3 || goal_world.size() != 3 || origin.size() != 3) {
		throw std::invalid_argument("Start, goal, and origin must be 3D points.");
	}
	if (esdf_map_nested.empty() || esdf_map_nested[0].empty() ||
	    esdf_map_nested[0][0].empty()) {
		throw std::invalid_argument("ESDF map cannot be empty.");
	}

	const int size_x = esdf_map_nested.size();
	const int size_y = esdf_map_nested[0].size();
	const int size_z = esdf_map_nested[0][0].size();

	// Coordinate conversion
	auto point_to_index = [&](const std::vector<double>& point) {
		int ix = static_cast<int>(std::floor((point[0] - origin[0]) / resolution));
		int iy = static_cast<int>(std::floor((point[1] - origin[1]) / resolution));
		int iz = static_cast<int>(std::floor((point[2] - origin[2]) / resolution));
		return std::make_tuple(ix, iy, iz);
	};

	auto [start_x, start_y, start_z] = point_to_index(start_world);
	auto [goal_x, goal_y, goal_z] = point_to_index(goal_world);

	// A* initialization
	std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>,
	                    Node::Compare>
	    open_set;
	std::vector<std::vector<std::vector<bool>>> closed_set(
	    size_x, std::vector<std::vector<bool>>(size_y, std::vector<bool>(size_z, false)));

	auto start_node = std::make_shared<Node>(
	    start_x, start_y, start_z, 0.0,
	    heuristic(start_x, start_y, start_z, goal_x, goal_y, goal_z));
	open_set.push(start_node);

	// 6-direction neighbors
	const int dx[] = {1, -1, 0, 0, 0, 0};
	const int dy[] = {0, 0, 1, -1, 0, 0};
	const int dz[] = {0, 0, 0, 0, 1, -1};

	std::shared_ptr<Node> goal_node_ptr = nullptr;
	int iterations = 0;

	// A* main loop
	while (!open_set.empty() && iterations < max_iterations) {
		iterations++;
		auto current_node = open_set.top();
		open_set.pop();

		if (closed_set[current_node->x][current_node->y][current_node->z]) {
			continue;
		}
		closed_set[current_node->x][current_node->y][current_node->z] = true;

		// Check if goal is reached
		if (current_node->x == goal_x && current_node->y == goal_y &&
		    current_node->z == goal_z) {
			goal_node_ptr = current_node;
			break;
		}

		// Explore neighbors
		for (int i = 0; i < 6; ++i) {
			int nx = current_node->x + dx[i];
			int ny = current_node->y + dy[i];
			int nz = current_node->z + dz[i];

			// Check bounds
			if (!isInBounds(nx, ny, nz, size_x, size_y, size_z)) {
				continue;
			}
			// Check if already in closed set
			if (closed_set[nx][ny][nz]) {
				continue;
			}
			// Check if obstacle
			if (isObstacle(nx, ny, nz, esdf_map_nested, safety_radius)) {
				continue;
			}

			double new_g = current_node->g + 1.0;  // Movement cost is 1
			double new_h = heuristic(nx, ny, nz, goal_x, goal_y, goal_z);
			auto neighbor = std::make_shared<Node>(nx, ny, nz, new_g, new_h, current_node);
			open_set.push(neighbor);
		}
	}

	// Path backtracking
	std::vector<std::vector<double>> path;
	if (goal_node_ptr) {
		auto current = goal_node_ptr;
		while (current != nullptr) {
			double world_x = origin[0] + (static_cast<double>(current->x) + 0.5) * resolution;
			double world_y = origin[1] + (static_cast<double>(current->y) + 0.5) * resolution;
			double world_z = origin[2] + (static_cast<double>(current->z) + 0.5) * resolution;
			path.push_back({world_x, world_y, world_z});
			current = current->parent;
		}
		std::reverse(path.begin(), path.end());
	}

	return path;
}

// --- pybind11 binding code ---
PYBIND11_MODULE(astar_planner, m)
{
	m.doc() = "C++ A* Global Planner for 3D ESDF Maps";

	m.def("astar3d_global_planning", &astar3d_global_planning,
	      "Performs A* search on a 3D ESDF map with 26-connectivity", py::arg("start"),
	      py::arg("goal"), py::arg("esdf_map"), py::arg("origin"), py::arg("resolution"),
	      py::arg("safety_radius"), py::arg("max_iterations") = 100000);

	m.def("astar3d_global_planning_simple", &astar3d_global_planning_simple,
	      "Performs A* search on a 3D ESDF map with 6-connectivity", py::arg("start"),
	      py::arg("goal"), py::arg("esdf_map"), py::arg("origin"), py::arg("resolution"),
	      py::arg("safety_radius"), py::arg("max_iterations") = 50000);
}