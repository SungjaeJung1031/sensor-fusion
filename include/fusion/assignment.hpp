#pragma once
// Who belongs to whom: pairs rows with columns so that the sum of the costs is as small as possible.
#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

constexpr double kImpossible = 1e6;  // a pair that must not be made

// The Hungarian algorithm. cost[row][column]; returns the column of each row, or -1.
inline std::vector<int> assign(const std::vector<std::vector<double>>& cost) {
  const int rows = static_cast<int>(cost.size());
  const int columns = rows > 0 ? static_cast<int>(cost[0].size()) : 0;
  if (rows == 0 || columns == 0) return std::vector<int>(rows, -1);
  // It needs at least as many columns as rows: add columns that stand for "nobody".
  const int n = rows, m = std::max(rows, columns);
  const auto at = [&](int r, int c) { return c < columns ? std::min(cost[r][c], kImpossible) : kImpossible; };

  // Rows and columns are counted from 1. owner[c] is the row that has column c, 0 if it's free.
  std::vector<double> row_price(n + 1, 0), column_price(m + 1, 0);
  std::vector<int> owner(m + 1, 0), previous(m + 1, 0);
  for (int r = 1; r <= n; ++r) {
    owner[0] = r;
    int c = 0;
    std::vector<double> cheapest(m + 1, std::numeric_limits<double>::infinity());
    std::vector<char> visited(m + 1, 0);
    do {  // look for a free column, moving other rows to another column where that is cheaper
      visited[c] = 1;
      const int from = owner[c];
      double step = std::numeric_limits<double>::infinity();
      int next = 0;
      for (int k = 1; k <= m; ++k) {
        if (visited[k]) continue;
        const double extra = at(from - 1, k - 1) - row_price[from] - column_price[k];
        if (extra < cheapest[k]) cheapest[k] = extra, previous[k] = c;
        if (cheapest[k] < step) step = cheapest[k], next = k;
      }
      for (int k = 0; k <= m; ++k) {
        if (visited[k])
          row_price[owner[k]] += step, column_price[k] -= step;
        else
          cheapest[k] -= step;
      }
      c = next;
    } while (owner[c] != 0);
    while (c != 0) {  // hand the columns on along the way back
      owner[c] = owner[previous[c]];
      c = previous[c];
    }
  }

  std::vector<int> result(rows, -1);
  for (int c = 1; c <= columns; ++c)
    if (owner[c] > 0 && at(owner[c] - 1, c - 1) < kImpossible) result[owner[c] - 1] = c - 1;
  return result;
}

// The simple alternative: take the cheapest pair, then the cheapest of what is left, and so on.
inline std::vector<int> assign_greedy(const std::vector<std::vector<double>>& cost) {
  const std::size_t rows = cost.size(), columns = rows > 0 ? cost[0].size() : 0;
  std::vector<int> result(rows, -1);
  std::vector<char> taken(columns, 0);
  for (;;) {
    double best = kImpossible;
    std::size_t row = 0, column = 0;
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < columns; ++c)
        if (result[r] < 0 && !taken[c] && cost[r][c] < best) best = cost[r][c], row = r, column = c;
    if (best >= kImpossible) return result;
    result[row] = static_cast<int>(column);
    taken[column] = 1;
  }
}
