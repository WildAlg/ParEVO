//EVOLVE-BLOCK-START
#include <iostream>
#include <vector>
#include <algorithm>
#include <map>
#include <cmath>

#include <parlay/sequence.h>
#include <parlay/primitives.h>
#include <parlay/parallel.h>

using namespace std;

// Structure to represent input edges
struct InputEdge {
    int u, v;
};

// Global data
vector<InputEdge> g_edges;
vector<int> g_colors;
int g_L, g_R, g_M;

// Recursive solver using divide and conquer
// edge_indices: indices of edges in the current subproblem
// K: max degree allowed in this subproblem (must be power of 2)
// color_start: the starting color index for this set of edges
void solve(parlay::sequence<int> edge_indices, int K, int color_start) {
    if (edge_indices.empty()) return;

    // Base case: if K=1, all edges get the same color
    if (K == 1) {
        for (int idx : edge_indices) {
            g_colors[idx] = color_start;
        }
        return;
    }

    // 1. Identify active nodes and map them to a local range [0, num_active-1]
    // This avoids iterating over all L+R nodes when the subgraph is small
    vector<int> nodes;
    nodes.reserve(edge_indices.size() * 2);
    for (int idx : edge_indices) {
        nodes.push_back(g_edges[idx].u);
        nodes.push_back(g_edges[idx].v);
    }
    
    // Sort and remove duplicates to get unique active nodes
    sort(nodes.begin(), nodes.end());
    nodes.erase(unique(nodes.begin(), nodes.end()), nodes.end());
    
    int num_active = nodes.size();
    int m = edge_indices.size();
    
    // 2. Build local adjacency list
    // Nodes S (source) and T (sink) are added at indices num_active and num_active + 1
    int S = num_active;
    int T = num_active + 1;
    
    // Adjacency list stores pairs: {target_local_idx, edge_index}
    // edge_index < m refers to real edges in edge_indices
    // edge_index >= m refers to dummy edges
    vector<vector<pair<int, int>>> adj(num_active + 2);
    vector<int> degree(num_active, 0);

    for (int i = 0; i < m; ++i) {
        int idx = edge_indices[i];
        // Map global IDs to local IDs using binary search
        int u = lower_bound(nodes.begin(), nodes.end(), g_edges[idx].u) - nodes.begin();
        int v = lower_bound(nodes.begin(), nodes.end(), g_edges[idx].v) - nodes.begin();
        
        adj[u].push_back({v, i});
        adj[v].push_back({u, i});
        degree[u]++;
        degree[v]++;
    }
    
    // 3. Add dummy edges to make the graph Eulerian (all even degrees)
    // S connects to odd-degree nodes in Left partition
    // T connects to odd-degree nodes in Right partition
    int dummy_idx = m;
    vector<int> odd_U, odd_V;
    
    for (int i = 0; i < num_active; ++i) {
        if (degree[i] % 2 != 0) {
            if (nodes[i] <= g_L) odd_U.push_back(i);
            else odd_V.push_back(i);
        }
    }
    
    for (int u : odd_U) {
        adj[u].push_back({S, dummy_idx});
        adj[S].push_back({u, dummy_idx});
        dummy_idx++;
    }
    
    for (int v : odd_V) {
        adj[v].push_back({T, dummy_idx});
        adj[T].push_back({v, dummy_idx});
        dummy_idx++;
    }
    
    // If S and T have odd degrees, connect them
    if (odd_U.size() % 2 != 0) {
        adj[S].push_back({T, dummy_idx});
        adj[T].push_back({S, dummy_idx});
        dummy_idx++;
    }
    
    // 4. Find Euler tours and split edges
    // We split edges into two sets based on alternating position in the Euler tour
    int total_edges_aug = dummy_idx;
    vector<bool> used(total_edges_aug, false);
    vector<int> ptr(adj.size(), 0); // Current edge pointer for Hierholzer's
    vector<uint8_t> assignment(m, 0); // 0 for set1, 1 for set2
    
    for (int i = 0; i < (int)adj.size(); ++i) {
        if (ptr[i] < (int)adj[i].size()) {
            // Hierholzer's algorithm or simple DFS to find cycles/paths
            vector<pair<int, int>> stack;
            stack.push_back({i, -1}); // {node, edge_from_parent}
            
            vector<int> circuit;
            
            while (!stack.empty()) {
                int u = stack.back().first;
                
                // Find first unused edge
                bool found = false;
                while (ptr[u] < (int)adj[u].size()) {
                    int edge_idx = adj[u][ptr[u]].second;
                    int v = adj[u][ptr[u]].first;
                    ptr[u]++;
                    
                    if (!used[edge_idx]) {
                        used[edge_idx] = true;
                        stack.push_back({v, edge_idx});
                        found = true;
                        break;
                    }
                }
                
                if (!found) {
                    // Backtrack and add edge to circuit
                    int edge_from_parent = stack.back().second;
                    stack.pop_back();
                    if (edge_from_parent != -1) {
                        circuit.push_back(edge_from_parent);
                    }
                }
            }
            
            // Assign colors alternatingly along the circuit
            for (size_t k = 0; k < circuit.size(); ++k) {
                int e = circuit[k];
                if (e < m) { // If it's a real edge
                    if (k % 2 == 0) assignment[e] = 0;
                    else assignment[e] = 1;
                }
            }
        }
    }
    
    // 5. Construct the two subproblems
    vector<int> s1, s2;
    s1.reserve(m/2 + 1);
    s2.reserve(m/2 + 1);
    
    for(int i = 0; i < m; ++i) {
        if (assignment[i] == 0) s1.push_back(edge_indices[i]);
        else s2.push_back(edge_indices[i]);
    }
    
    parlay::sequence<int> seq1(s1.begin(), s1.end());
    parlay::sequence<int> seq2(s2.begin(), s2.end());
    
    // 6. Recurse in parallel
    parlay::par_do(
        [&]() { solve(seq1, K/2, color_start); },
        [&]() { solve(seq2, K/2, color_start + K/2); }
    );
}

int main() {
    // Optimize I/O operations
    ios_base::sync_with_stdio(false);
    cin.tie(NULL);
    
    if (!(cin >> g_L >> g_R >> g_M)) return 0;
    
    g_edges.resize(g_M);
    g_colors.resize(g_M);
    
    // Calculate degrees to determine the initial K (power of 2 >= max_degree)
    vector<int> degrees(g_L + g_R + 1, 0);
    
    for (int i = 0; i < g_M; ++i) {
        cin >> g_edges[i].u >> g_edges[i].v;
        // Adjust right side indices to be unique (L+1 to L+R)
        g_edges[i].v += g_L;
        
        degrees[g_edges[i].u]++;
        degrees[g_edges[i].v]++;
    }
    
    int max_deg = 0;
    for (int d : degrees) max_deg = max(max_deg, d);
    
    // Find smallest power of 2 >= max_deg
    int K = 1;
    while (K < max_deg) K *= 2;
    
    // Initial edge indices [0, 1, ..., M-1]
    parlay::sequence<int> initial_indices(g_M);
    for(int i=0; i<g_M; ++i) initial_indices[i] = i;
    
    // Solve the problem
    solve(initial_indices, K, 1);
    
    // Output results
    cout << K << "\n";
    for (int i = 0; i < g_M; ++i) {
        cout << g_colors[i] << "\n";
    }
    
    return 0;
}
//EVOLVE-BLOCK-END