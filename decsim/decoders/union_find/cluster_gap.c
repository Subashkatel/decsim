/* The cluster gap: the shortest odd closed walk of one growth.
 *
 * The contract is in cluster_gap.h. Every edge becomes a chain of
 * segments split at its interval's ticks; a segment the growth covered
 * costs nothing, an uncovered one costs its length, and the first
 * segment of an edge carries the edge's logical parity. The answer is
 * the minimum over nodes v of the distance from state (v, 0) to state
 * (v, 1) on the parity-doubled node set, which is the odd closed walk
 * Meister et al. arXiv:2405.07433 Definition 9 asks for.
 *
 * Each source is a Dijkstra with a binary heap over those states,
 * cut off at the best walk found so far, or run to its own walk when
 * every source's walk is marked. A minimum over sources does not
 * depend on the order the sources are visited nor on the cutoff.
 * An odd closed walk crosses a segment of odd parity, and a closed walk
 * may start at any node it passes, so the minimum over every node is
 * the minimum over the node each odd segment leaves from: the sources
 * are those nodes alone, each walked once, in edge order.
 *
 * Nothing here recurses and nothing allocates once the quotient graph
 * stands: one workspace is taken at the top and released on every path
 * out, and a generation stamp rather than a pass over every state
 * separates one source's distances from the next's.
 */

#include "cluster_gap.h"

#include "graph_workspace.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* An open edge splits at zero, both interval bounds and its length. */
enum { maximum_coordinates = 4 };

static const int64_t unreachable_distance = INT64_MAX;

/* One growth, as the caller laid it out. */
struct gap_inputs {
  int32_t detector_count;
  int32_t edge_count;
  const int32_t *endpoint_a;
  const int32_t *endpoint_b;
  const int64_t *length_half_ticks;
  const uint8_t *logical_parity;
  const uint8_t *interval_is_closed;
  const int64_t *interval_lower_tick;
  const int64_t *interval_upper_tick;
};

/* Everything one walk needs beyond the caller's buffers.
 *
 * A detector is its own node, the boundary is the node numbered
 * detector_count, and an edge's interior splits are the nodes from
 * edge_split_base upward, one per coordinate between the first and the
 * last. A segment holds two adjacency slots, one at each of its ends.
 * A search state is 2 * node + parity. source_walked marks the nodes a
 * search has already started from. adjacency_edge is the edge a slot's
 * segment belongs to, and a state's predecessor is the state and the
 * slot it was last reached by, so the edges of a walk can be read back.
 */
struct workspace {
  int64_t *edge_coordinates;
  int32_t *edge_coordinate_count;
  int32_t *edge_split_base;
  int32_t *adjacency_start;
  int32_t *adjacency_cursor;
  int32_t *adjacency_neighbor;
  int64_t *adjacency_weight;
  uint8_t *adjacency_parity;
  int32_t *adjacency_edge;
  int64_t *distance;
  int32_t *distance_stamp;
  int32_t *predecessor_state;
  int32_t *predecessor_slot;
  int64_t *heap_distance;
  int32_t *heap_state;
  uint8_t *source_walked;
};

/* One source's search over the workspace's arrays. orders_ties_by_state
 * pops two states at one distance in state order, as a heap of
 * (distance, node, parity) tuples does; otherwise the heap's own layout
 * decides. */
struct search {
  int64_t *heap_distance;
  int32_t *heap_state;
  int32_t heap_size;
  int32_t heap_capacity;
  int64_t *distance;
  int32_t *distance_stamp;
  int32_t *predecessor_state;
  int32_t *predecessor_slot;
  int32_t generation;
  int32_t orders_ties_by_state;
};

static void release_workspace(struct workspace *workspace) {
  free(workspace->edge_coordinates);
  free(workspace->edge_coordinate_count);
  free(workspace->edge_split_base);
  free(workspace->adjacency_start);
  free(workspace->adjacency_cursor);
  free(workspace->adjacency_neighbor);
  free(workspace->adjacency_weight);
  free(workspace->adjacency_parity);
  free(workspace->adjacency_edge);
  free(workspace->distance);
  free(workspace->distance_stamp);
  free(workspace->predecessor_state);
  free(workspace->predecessor_slot);
  free(workspace->heap_distance);
  free(workspace->heap_state);
  free(workspace->source_walked);
  memset(workspace, 0, sizeof(*workspace));
}

/* Every pointer is null until it is taken, so a failed take is released
 * by the same call that releases a whole workspace. */
static int32_t take_edge_layout(struct workspace *workspace,
                                int32_t edge_count) {
  int32_t coordinate_count = maximum_coordinates * edge_count;
  int32_t taken = 1;
  memset(workspace, 0, sizeof(*workspace));
  workspace->edge_coordinates =
      allocate_array(coordinate_count, sizeof(int64_t), &taken);
  workspace->edge_coordinate_count =
      allocate_array(edge_count, sizeof(int32_t), &taken);
  workspace->edge_split_base =
      allocate_array(edge_count, sizeof(int32_t), &taken);
  return taken;
}

/* The pushes one source can make: two per adjacency slot, one from each
 * parity state of the node the slot leaves, and the source itself, with
 * one to spare. */
static int32_t heap_capacity_for(int32_t slot_count) {
  return 2 * slot_count + 2;
}

/* The node count and the slot count are known only once every edge has
 * been split, so the rest of the workspace is taken after the layout. */
static int32_t take_quotient_graph(struct workspace *workspace,
                                   int32_t node_count, int32_t slot_count) {
  int32_t state_count = 2 * node_count;
  int32_t heap_capacity = heap_capacity_for(slot_count);
  int32_t taken = 1;
  workspace->adjacency_start =
      allocate_array(node_count + 1, sizeof(int32_t), &taken);
  workspace->adjacency_cursor =
      allocate_array(node_count, sizeof(int32_t), &taken);
  workspace->adjacency_neighbor =
      allocate_array(slot_count, sizeof(int32_t), &taken);
  workspace->adjacency_weight =
      allocate_array(slot_count, sizeof(int64_t), &taken);
  workspace->adjacency_parity =
      allocate_array(slot_count, sizeof(uint8_t), &taken);
  workspace->adjacency_edge =
      allocate_array(slot_count, sizeof(int32_t), &taken);
  workspace->distance = allocate_array(state_count, sizeof(int64_t), &taken);
  workspace->distance_stamp =
      allocate_array(state_count, sizeof(int32_t), &taken);
  workspace->predecessor_state =
      allocate_array(state_count, sizeof(int32_t), &taken);
  workspace->predecessor_slot =
      allocate_array(state_count, sizeof(int32_t), &taken);
  workspace->heap_distance =
      allocate_array(heap_capacity, sizeof(int64_t), &taken);
  workspace->heap_state =
      allocate_array(heap_capacity, sizeof(int32_t), &taken);
  workspace->source_walked =
      allocate_array(node_count, sizeof(uint8_t), &taken);
  return taken;
}

static void sort_coordinates(int64_t *values, int32_t count) {
  for (int32_t index = 1; index < count; ++index) {
    int64_t value = values[index];
    int32_t place = index;
    while (place > 0 && values[place - 1] > value) {
      values[place] = values[place - 1];
      place -= 1;
    }
    values[place] = value;
  }
}

/* Ascending values with the repeats dropped, compacted in place. */
static int32_t unique_coordinates(int64_t *values, int32_t count) {
  int32_t kept = 0;
  for (int32_t index = 0; index < count; ++index) {
    if (kept > 0 && values[index] == values[kept - 1]) {
      continue;
    }
    values[kept] = values[index];
    kept += 1;
  }
  return kept;
}

/* The tick coordinates where one edge's segments meet, ascending.
 *
 * A closed edge is one segment from zero to its length, and stays one
 * segment when that length is zero; an open edge splits at its
 * interval's bounds as well, and a bound that repeats another
 * coordinate adds no segment. */
static int32_t split_coordinates(const struct gap_inputs *inputs,
                                 int32_t edge_index, int64_t *coordinates) {
  int64_t length = inputs->length_half_ticks[edge_index];
  coordinates[0] = 0;
  if (inputs->interval_is_closed[edge_index]) {
    coordinates[1] = length;
    return 2;
  }
  coordinates[1] = inputs->interval_lower_tick[edge_index];
  coordinates[2] = inputs->interval_upper_tick[edge_index];
  coordinates[3] = length;
  sort_coordinates(coordinates, maximum_coordinates);
  return unique_coordinates(coordinates, maximum_coordinates);
}

/* The segment's cost: zero where the growth covered it. */
static int64_t segment_weight(const struct gap_inputs *inputs,
                              int32_t edge_index, int64_t lower,
                              int64_t upper) {
  if (inputs->interval_is_closed[edge_index]) {
    return 0;
  }
  if (upper <= inputs->interval_lower_tick[edge_index]) {
    return 0;
  }
  if (lower >= inputs->interval_upper_tick[edge_index]) {
    return 0;
  }
  if (lower < 0 || upper < lower) {
    return 0;
  }
  return upper - lower;
}

/* The node at one position of an edge's chain: its two endpoints at the
 * ends and an interior split between them. */
static int32_t path_node(const struct gap_inputs *inputs,
                         const struct workspace *workspace,
                         int32_t edge_index, int32_t position,
                         int32_t segment_count) {
  if (position == 0) {
    int32_t detector = inputs->endpoint_a[edge_index];
    return endpoint_node(detector, inputs->detector_count);
  }
  if (position == segment_count) {
    int32_t detector = inputs->endpoint_b[edge_index];
    return endpoint_node(detector, inputs->detector_count);
  }
  int32_t base = workspace->edge_split_base[edge_index];
  return base + position - 1;
}

/* Split every edge and number its interior nodes, and count the slots
 * the segments will need. Returns the quotient graph's node count. */
static int32_t lay_out_edges(const struct gap_inputs *inputs,
                             struct workspace *workspace,
                             int32_t *slot_count) {
  int32_t node_count = inputs->detector_count + 1;
  int32_t slots = 0;
  for (int32_t edge = 0; edge < inputs->edge_count; ++edge) {
    int32_t first = maximum_coordinates * edge;
    int64_t *coordinates = &workspace->edge_coordinates[first];
    int32_t count = split_coordinates(inputs, edge, coordinates);
    workspace->edge_coordinate_count[edge] = count;
    workspace->edge_split_base[edge] = node_count;
    int32_t interior = count - 2;
    if (interior > 0) {
      node_count += interior;
    }
    slots += 2 * (count - 1);
  }
  *slot_count = slots;
  return node_count;
}

/* Each node's segment count, left one place so the offsets follow. */
static void count_node_degrees(const struct gap_inputs *inputs,
                               struct workspace *workspace) {
  for (int32_t edge = 0; edge < inputs->edge_count; ++edge) {
    int32_t segment_count = workspace->edge_coordinate_count[edge] - 1;
    for (int32_t segment = 0; segment < segment_count; ++segment) {
      int32_t next = segment + 1;
      int32_t left = path_node(inputs, workspace, edge, segment,
                               segment_count);
      int32_t right = path_node(inputs, workspace, edge, next, segment_count);
      workspace->adjacency_start[left + 1] += 1;
      workspace->adjacency_start[right + 1] += 1;
    }
  }
}

static void offsets_from_degrees(struct workspace *workspace,
                                 int32_t node_count) {
  int32_t running = 0;
  for (int32_t node = 0; node <= node_count; ++node) {
    int32_t degree = workspace->adjacency_start[node];
    running += degree;
    workspace->adjacency_start[node] = running;
  }
}

static void place_slot(struct workspace *workspace, int32_t node,
                       int32_t neighbor, int64_t weight, uint8_t parity,
                       int32_t edge) {
  int32_t slot = workspace->adjacency_cursor[node];
  workspace->adjacency_cursor[node] = slot + 1;
  workspace->adjacency_neighbor[slot] = neighbor;
  workspace->adjacency_weight[slot] = weight;
  workspace->adjacency_parity[slot] = parity;
  workspace->adjacency_edge[slot] = edge;
}

/* One edge's chain: the logical parity rides the boundary-incident segment
 * when endpoint_b < 0 (so all boundary-incident odd edges share the single
 * boundary source node `detector_count`), and segment 0 otherwise. */
static void place_edge_segments(const struct gap_inputs *inputs,
                                struct workspace *workspace, int32_t edge) {
  int32_t first = maximum_coordinates * edge;
  const int64_t *coordinates = &workspace->edge_coordinates[first];
  int32_t segment_count = workspace->edge_coordinate_count[edge] - 1;
  int32_t parity_segment =
      (inputs->endpoint_b[edge] < 0) ? (segment_count - 1) : 0;
  uint8_t edge_parity = (uint8_t)(inputs->logical_parity[edge] & 1u);
  for (int32_t segment = 0; segment < segment_count; ++segment) {
    int32_t next = segment + 1;
    int64_t lower = coordinates[segment];
    int64_t upper = coordinates[next];
    int64_t weight = segment_weight(inputs, edge, lower, upper);
    uint8_t parity = (segment == parity_segment) ? edge_parity : 0;
    int32_t left = path_node(inputs, workspace, edge, segment, segment_count);
    int32_t right = path_node(inputs, workspace, edge, next, segment_count);
    place_slot(workspace, left, right, weight, parity, edge);
    place_slot(workspace, right, left, weight, parity, edge);
  }
}

static void place_segments(const struct gap_inputs *inputs,
                           struct workspace *workspace, int32_t node_count) {
  for (int32_t node = 0; node < node_count; ++node) {
    workspace->adjacency_cursor[node] = workspace->adjacency_start[node];
  }
  for (int32_t edge = 0; edge < inputs->edge_count; ++edge) {
    place_edge_segments(inputs, workspace, edge);
  }
}

static void search_over(struct search *search, struct workspace *workspace,
                        int32_t slot_count) {
  search->heap_distance = workspace->heap_distance;
  search->heap_state = workspace->heap_state;
  search->heap_size = 0;
  search->heap_capacity = heap_capacity_for(slot_count);
  search->distance = workspace->distance;
  search->distance_stamp = workspace->distance_stamp;
  search->predecessor_state = workspace->predecessor_state;
  search->predecessor_slot = workspace->predecessor_slot;
  search->generation = 0;
  search->orders_ties_by_state = 0;
}

/* Whether the first entry pops before the second. */
static int32_t heap_before(const struct search *search, int64_t distance,
                           int32_t state, int64_t other_distance,
                           int32_t other_state) {
  if (distance != other_distance) {
    return distance < other_distance;
  }
  return search->orders_ties_by_state && state < other_state;
}

/* A state is pushed only when its distance falls, and a state is
 * processed once, so the pushes of one source are bounded by the
 * relaxations its states can make: two pushes per adjacency slot, one
 * from each parity state of the node the slot leaves, and the source
 * itself. */
static void heap_push(struct search *search, int64_t distance,
                      int32_t state) {
  assert(search->heap_size < search->heap_capacity);
  int32_t place = search->heap_size;
  search->heap_size += 1;
  while (place > 0) {
    int32_t parent = (place - 1) / 2;
    if (!heap_before(search, distance, state, search->heap_distance[parent],
                     search->heap_state[parent])) {
      break;
    }
    search->heap_distance[place] = search->heap_distance[parent];
    search->heap_state[place] = search->heap_state[parent];
    place = parent;
  }
  search->heap_distance[place] = distance;
  search->heap_state[place] = state;
}

static int64_t heap_pop(struct search *search, int32_t *state) {
  int64_t smallest = search->heap_distance[0];
  *state = search->heap_state[0];
  search->heap_size -= 1;
  int64_t distance = search->heap_distance[search->heap_size];
  int32_t moved = search->heap_state[search->heap_size];
  int32_t place = 0;
  int32_t child = 1;
  while (child < search->heap_size) {
    int32_t right = child + 1;
    if (right < search->heap_size &&
        heap_before(search, search->heap_distance[right],
                    search->heap_state[right], search->heap_distance[child],
                    search->heap_state[child])) {
      child = right;
    }
    if (!heap_before(search, search->heap_distance[child],
                     search->heap_state[child], distance, moved)) {
      break;
    }
    search->heap_distance[place] = search->heap_distance[child];
    search->heap_state[place] = search->heap_state[child];
    place = child;
    child = 2 * place + 1;
  }
  search->heap_distance[place] = distance;
  search->heap_state[place] = moved;
  return smallest;
}

/* A stamp from an earlier source stands for a distance this source has
 * not reached yet. */
static int64_t state_distance(const struct search *search, int32_t state) {
  if (search->distance_stamp[state] != search->generation) {
    return unreachable_distance;
  }
  return search->distance[state];
}

static void set_state_distance(struct search *search, int32_t state,
                               int64_t distance) {
  search->distance_stamp[state] = search->generation;
  search->distance[state] = distance;
}

static void relax_neighbors(struct search *search,
                            const struct workspace *workspace, int32_t state,
                            int64_t distance) {
  int32_t node = state / 2;
  int32_t parity = state % 2;
  int32_t first = workspace->adjacency_start[node];
  int32_t last = workspace->adjacency_start[node + 1];
  for (int32_t slot = first; slot < last; ++slot) {
    int32_t neighbor = workspace->adjacency_neighbor[slot];
    int32_t crossed = parity ^ (int32_t)(workspace->adjacency_parity[slot] & 1u);
    int32_t neighbor_state = 2 * neighbor + crossed;
    int64_t weight = workspace->adjacency_weight[slot];
    if (weight < 0 || weight >= unreachable_distance - distance) {
      continue;
    }
    int64_t candidate = distance + weight;
    int64_t known = state_distance(search, neighbor_state);
    if (candidate >= known) {
      continue;
    }
    set_state_distance(search, neighbor_state, candidate);
    search->predecessor_state[neighbor_state] = state;
    search->predecessor_slot[neighbor_state] = slot;
    heap_push(search, candidate, neighbor_state);
  }
}

/* The shortest closed odd walk from one node while it is under the
 * running bound, and the bound itself otherwise. */
static int64_t shortest_odd_walk_from(struct search *search,
                                      const struct workspace *workspace,
                                      int32_t reference_node,
                                      int64_t shortest) {
  int32_t source_state = 2 * reference_node;
  int32_t target_state = source_state + 1;
  search->generation += 1;
  search->heap_size = 0;
  set_state_distance(search, source_state, 0);
  heap_push(search, 0, source_state);
  while (search->heap_size > 0) {
    int32_t state = 0;
    int64_t distance = heap_pop(search, &state);
    int64_t known = state_distance(search, state);
    if (distance != known) {
      continue;
    }
    if (distance >= shortest) {
      return shortest;
    }
    if (state == target_state) {
      return distance;
    }
    relax_neighbors(search, workspace, state, distance);
  }
  return shortest;
}

/* The edges one source's shortest odd walk crosses, read back from its
 * target state along the predecessors this source's search set. Every
 * state on that chain was reached in this search and popped before it
 * was relaxed from, so the chain ends at the source. */
static void mark_walk_edges(const struct search *search,
                            const struct workspace *workspace,
                            int32_t reference_node, uint8_t *walk_edge) {
  int32_t source_state = 2 * reference_node;
  int32_t state = source_state + 1;
  while (state != source_state) {
    int32_t slot = search->predecessor_slot[state];
    int32_t edge = workspace->adjacency_edge[slot];
    walk_edge[edge] = 1;
    state = search->predecessor_state[state];
  }
}

/* What walk_edge receives (cluster_gap.h): nothing when it is null, the
 * shortest walk alone, or every source's walk under the limit. */
struct walk_marks {
  uint8_t *walk_edge;
  double limit_half_ticks;
  int32_t marks_every_walk;
};

/* Mark one source's walk, found at length found. Under the limit every
 * source's walk under it adds its edges; otherwise a shorter walk
 * replaces the marks of a longer one. */
static void mark_found_walk(const struct search *search,
                            const struct workspace *workspace,
                            const struct walk_marks *marks,
                            int32_t edge_count, int32_t reference_node,
                            int64_t found, int64_t shortest) {
  if (marks->marks_every_walk) {
    int32_t is_under = found != unreachable_distance &&
                       (double)found < marks->limit_half_ticks;
    if (is_under) {
      mark_walk_edges(search, workspace, reference_node, marks->walk_edge);
    }
    return;
  }
  if (found < shortest && marks->walk_edge != NULL) {
    memset(marks->walk_edge, 0, (size_t)edge_count);
    mark_walk_edges(search, workspace, reference_node, marks->walk_edge);
  }
}

/* Walk the boundary node first when any boundary-incident edge carries odd
 * parity (collapsing all boundary-incident odd edges into a single Dijkstra),
 * then walk endpoint_a of every interior odd edge (endpoint_b >= 0). */
static int64_t walk_from_odd_segments(struct search *search,
                                      const struct gap_inputs *inputs,
                                      struct workspace *workspace,
                                      const struct walk_marks *marks) {
  int64_t shortest = unreachable_distance;
  int32_t boundary_node = inputs->detector_count;
  int32_t has_boundary_odd = 0;
  for (int32_t edge = 0; edge < inputs->edge_count; ++edge) {
    if ((inputs->logical_parity[edge] & 1u) && inputs->endpoint_b[edge] < 0) {
      has_boundary_odd = 1;
      break;
    }
  }
  if (has_boundary_odd) {
    workspace->source_walked[boundary_node] = 1;
    int64_t bound =
        marks->marks_every_walk ? unreachable_distance : shortest;
    int64_t found =
        shortest_odd_walk_from(search, workspace, boundary_node, bound);
    mark_found_walk(search, workspace, marks, inputs->edge_count, boundary_node,
                    found, shortest);
    if (found < shortest) {
      shortest = found;
    }
  }
  for (int32_t edge = 0; edge < inputs->edge_count; ++edge) {
    if (!(inputs->logical_parity[edge] & 1u) || inputs->endpoint_b[edge] < 0) {
      continue;
    }
    int32_t detector = inputs->endpoint_a[edge];
    int32_t node = endpoint_node(detector, inputs->detector_count);
    if (workspace->source_walked[node]) {
      continue;
    }
    workspace->source_walked[node] = 1;
    int64_t bound = shortest;
    if (marks->marks_every_walk) {
      bound = unreachable_distance;
    }
    int64_t found = shortest_odd_walk_from(search, workspace, node, bound);
    mark_found_walk(search, workspace, marks, inputs->edge_count, node, found,
                    shortest);
    if (found < shortest) {
      shortest = found;
    }
  }
  return shortest;
}

int32_t union_find_cluster_gap(
    int32_t detector_count, int32_t edge_count, const int32_t *endpoint_a,
    const int32_t *endpoint_b, const int64_t *length_half_ticks,
    const uint8_t *logical_parity, const uint8_t *interval_is_closed,
    const int64_t *interval_lower_tick, const int64_t *interval_upper_tick,
    double walk_limit_half_ticks, int64_t *gap_half_ticks,
    uint8_t *walk_edge) {
  struct gap_inputs inputs;
  inputs.detector_count = detector_count;
  inputs.edge_count = edge_count;
  inputs.endpoint_a = endpoint_a;
  inputs.endpoint_b = endpoint_b;
  inputs.length_half_ticks = length_half_ticks;
  inputs.logical_parity = logical_parity;
  inputs.interval_is_closed = interval_is_closed;
  inputs.interval_lower_tick = interval_lower_tick;
  inputs.interval_upper_tick = interval_upper_tick;
  *gap_half_ticks = union_find_cluster_gap_unreachable;
  if (walk_edge != NULL) {
    memset(walk_edge, 0, (size_t)edge_count);
  }
  struct workspace workspace;
  if (!take_edge_layout(&workspace, edge_count)) {
    release_workspace(&workspace);
    return union_find_out_of_memory;
  }
  int32_t slot_count = 0;
  int32_t node_count = lay_out_edges(&inputs, &workspace, &slot_count);
  if (!take_quotient_graph(&workspace, node_count, slot_count)) {
    release_workspace(&workspace);
    return union_find_out_of_memory;
  }
  count_node_degrees(&inputs, &workspace);
  offsets_from_degrees(&workspace, node_count);
  place_segments(&inputs, &workspace, node_count);
  struct walk_marks marks;
  marks.walk_edge = walk_edge;
  marks.limit_half_ticks = walk_limit_half_ticks;
  marks.marks_every_walk = walk_edge != NULL && walk_limit_half_ticks >= 0;
  struct search search;
  search_over(&search, &workspace, slot_count);
  search.orders_ties_by_state = marks.marks_every_walk;
  int64_t shortest =
      walk_from_odd_segments(&search, &inputs, &workspace, &marks);
  release_workspace(&workspace);
  if (shortest != unreachable_distance) {
    *gap_half_ticks = shortest;
  }
  return union_find_ok;
}
