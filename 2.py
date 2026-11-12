import json
import ast
import numpy as np

with open('2.txt', 'r') as f:
    start = ast.literal_eval(f.readline())
    end = ast.literal_eval(f.readline())
    matrix_str = str(f.read().replace('\n', '').replace('S', '0').replace('E', '0'))
    matrix = np.array(json.loads(matrix_str))

start, end = tuple(start), tuple(end)
print(f'start: {start}')
print(f'end: {end}')
print(matrix)


def h(x):
    return abs(x[0] - end[0]) + abs(x[1] - end[1])


def move(x):
    a = [(x[0] - 1, x[1]), (x[0] + 1, x[1]),
         (x[0], x[1] - 1), (x[0], x[1] + 1)]
    return [p for p in a
            if 0 <= p[0] < matrix.shape[0]
            and 0 <= p[1] < matrix.shape[1]]


nodes = {0: [start, 0, None]}
next_id = 1
open_list = [(h(start), 0)]
best_g = {start: 0}

end_id = None
while open_list:
    idx = min(range(len(open_list)), key=lambda i: open_list[i][0])
    f, nid = open_list.pop(idx)

    pos, gval, parent = nodes[nid]

    if pos == end:
        end_id = nid
        break

    for nb in move(pos):
        step_cost = matrix[nb]
        ng = gval + step_cost
        if ng >= best_g.get(nb, float('inf')):
            continue
        best_g[nb] = ng
        nodes[next_id] = [nb, ng, nid]
        open_list.append((ng + h(nb), next_id))
        next_id += 1

total_cost = 0
cur = end_id
path = []
while cur is not None:
    pos = nodes[cur][0]
    total_cost += matrix[pos]
    path.insert(0, pos)
    cur = nodes[cur][2]

print(total_cost)