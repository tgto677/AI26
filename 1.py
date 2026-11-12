import json
import ast
import numpy as np

with open('1.txt', 'r') as f:
    start = ast.literal_eval(f.readline())
    end = ast.literal_eval(f.readline())
    matrix = np.array(json.loads(
        f.read().replace('\n', '').replace("'", '"')))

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
            and 0 <= p[1] < matrix.shape[1]
            and matrix[p] != 'X']


nodes = {0: [start, 0, None]}
next_id = 1
rec = [(h(start), 0)]
best_g = {start: 0}

end_id = None
while rec:
    idx = min(range(len(rec)), key=lambda i: rec[i][0])
    f, nid = rec.pop(idx)

    pos, gval, parent = nodes[nid]
    if pos == end:
        end_id = nid
        break

    for nb in move(pos):
        ng = gval + 1
        if ng >= best_g.get(nb, float('inf')):
            continue
        best_g[nb] = ng
        nodes[next_id] = [nb, ng, nid]
        rec.append((ng + h(nb), next_id))
        next_id += 1

output = []
cur = end_id
while cur is not None:
    output.insert(0, nodes[cur][0])
    cur = nodes[cur][2]

print(output)