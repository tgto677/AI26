import numpy as np
import time

X = float('inf')
matrix = np.array([
    [1, 1, 1, X, 2, 1, 1],
    [1, X, 6, X, 1, X, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [X, 1, X, 8, X, 1, X],
    [1, 1, 1, 1, 1, 1, 1],
    [1, X, 9, X, 1, X, 1],
    [1, 1, 1, X, 1, 1, 1]
])

treasures = {
    'T1': [(0, 6), 9],
    'T2': [(2, 2), 6],
    'T3': [(4, 4), 7],
    'T4': [(6, 0), 7]
}

A = (0, 0)
B = (6, 6)


def next(x):
    res = [(x[0] - 1, x[1]), (x[0] + 1, x[1]), (x[0], x[1] - 1), (x[0], x[1] + 1)]
    return [each for each in res 
            if each[0] in range(0, matrix.shape[0]) 
            and each[1] in range(0, matrix.shape[1]) 
            and matrix[each] != X]


def h(x, t):
    return abs(x[0] - t[0]) + abs(x[1] - t[1])


def g(id, rec):
    res = 0
    cost = matrix[rec[id][0]]
    parent_id = rec[id][2]
    while parent_id is not None:
        res += cost
        cost = matrix[rec[parent_id][0]]
        parent_id = rec[parent_id][2]
    return res


def d(x, t):
    if x == t:
        return 0
    rec = [[x, h(x, t), None, False]]
    cur = x
    cur_id = 0
    id = 0
    while cur != t:
        rec[cur_id][3] = True
        new = next(cur)
        for each in new:
            id += 1
            rec.append([each, 0, cur_id, False])
            rec[-1][1] = h(each, t) + g(id, rec)
        sorted_res = sorted([each for each in rec if not each[3]], key=lambda x: x[1])
        new_cur = sorted_res[0]
        if new_cur[0] == cur:
            new_cur = sorted_res[1]
        cur_id = rec.index(new_cur)
        cur = new_cur[0]
        if cur == t:
            t_list = rec[cur_id]
            t_id = rec.index(t_list)

    total_cost = 0
    cost_cur = t_id
    while rec[cost_cur][2] is not None:
        total_cost += matrix[rec[cost_cur][0]]
        cost_cur = rec[cost_cur][2]

    return total_cost


class GameState:
    def __init__(self, pos_a, pos_b, remaining_treasures, score_a=0, score_b=0):
        self.pos_a = pos_a
        self.pos_b = pos_b
        self.remaining = tuple(sorted(remaining_treasures))
        self.score_a = score_a
        self.score_b = score_b


def minimax(state, depth, ismax):
    if depth == 0 or not state.remaining:
        return state.score_a - state.score_b

    current_pos = state.pos_a if ismax else state.pos_b
    
    if ismax:
        max_eval = -float('inf')
        for t in state.remaining:
            for val in treasures.values():
                if val[0] == t:
                    t_val = val[1]
                    break
            d = distance_matrix[nodes.index(current_pos), nodes.index(t)]
            gain = t_val - d
            
            next_remaining = list(state.remaining)
            next_remaining.remove(t)
            
            new_state = GameState(
                t, state.pos_b, next_remaining,
                state.score_a + gain, state.score_b
            )
            eval = minimax(new_state, depth - 1, False)
            max_eval = max(max_eval, eval)
        return max_eval
    else:
        min_eval = float('inf')
        for t in state.remaining:
            for val in treasures.values():
                if val[0] == t:
                    t_val = val[1]
                    break
            d = distance_matrix[nodes.index(current_pos), nodes.index(t)]
            gain = t_val - d
            
            next_remaining = list(state.remaining)
            next_remaining.remove(t)
            
            new_state = GameState(
                state.pos_a, t, next_remaining,
                state.score_a, state.score_b + gain
            )
            eval = minimax(new_state, depth - 1, True)
            min_eval = min(min_eval, eval)
        return min_eval

def alpha_beta(state, depth, alpha, beta, ismax):
    if depth == 0 or not state.remaining:
        return state.score_a - state.score_b

    current_pos = state.pos_a if ismax else state.pos_b

    if ismax:
        max_eval = -float('inf')
        for t in state.remaining:
            for val in treasures.values():
                if val[0] == t:
                    t_val = val[1]
                    break
            d = distance_matrix[nodes.index(current_pos), nodes.index(t)]
            gain = t_val - d
            
            next_remaining = list(state.remaining)
            next_remaining.remove(t)
            
            new_state = GameState(
                t, state.pos_b, next_remaining,
                state.score_a + gain, state.score_b
            )
            eval = alpha_beta(new_state, depth - 1, alpha, beta, False)
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for t in state.remaining:
            for val in treasures.values():
                if val[0] == t:
                    t_val = val[1]
                    break
            d = distance_matrix[nodes.index(current_pos), nodes.index(t)]
            gain = t_val - d
            
            next_remaining = list(state.remaining)
            next_remaining.remove(t)
            
            new_state = GameState(
                state.pos_a, t, next_remaining,
                state.score_a, state.score_b + gain
            )
            eval = alpha_beta(new_state, depth - 1, alpha, beta, True)
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def find_best_move(depth, method):
    initial_state = GameState(A, B, [val[0] for val in treasures.values()])
    best_value = -float('inf')
    best_target = None
    
    alpha = -float('inf')
    beta = float('inf')
    
    for t in initial_state.remaining:
        for val in treasures.values():
            if val[0] == t:
                t_val = val[1]
                break
        d = distance_matrix[nodes.index(A), nodes.index(t)]
        gain = t_val - d
        
        next_remaining = list(initial_state.remaining)
        next_remaining.remove(t)
        
        new_state = GameState(
            t, B, next_remaining,
            gain, 0
        )
        if method == 'minimax':
            val = minimax(new_state, depth - 1, False)
        elif method == 'alpha-beta':
            val = alpha_beta(new_state, depth - 1, alpha, beta, False)
        
        if val > best_value:
            best_value = val
            best_target = t
        alpha = max(alpha, best_value)
        
    return best_target, best_value


if __name__ == '__main__':
    print('距离矩阵:')
    nodes = [A, B] + [val[0] for val in treasures.values()]
    node_num = len(nodes)
    distance_matrix = np.zeros((node_num, node_num))
    for i in range(node_num):
        for j in range(node_num):
            distance_matrix[i, j] = d(nodes[i], nodes[j])
    print(distance_matrix.astype(int))

    print('minimax输出:')
    target_h2, val_h2 = find_best_move(2, 'minimax')
    h2 = [key for key, val in treasures.items() if val[0] == target_h2][0]
    print(f"H = {2}  => {{\"best_target\": \"{h2}\", \"best_value\": {int(val_h2)}}}")
    
    target_h4, val_h4 = find_best_move(4, 'minimax')
    h4 = [key for key, val in treasures.items() if val[0] == target_h4][0]
    print(f"H = {4}  => {{\"best_target\": \"{h4}\", \"best_value\": {int(val_h4)}}}")
    
    print('alpha-beta剪枝输出:')
    start = time.time()
    target_h2, val_h2 = find_best_move(2, 'alpha-beta')
    h2 = [key for key, val in treasures.items() if val[0] == target_h2][0]
    print(f"H = {2}  => {{\"best_target\": \"{h2}\", \"best_value\": {int(val_h2)}}}")
    print(f'用时: {time.time() - start}')
    
    target_h4, val_h4 = find_best_move(4, 'alpha-beta')
    h4 = [key for key, val in treasures.items() if val[0] == target_h4][0]
    print(f"H = {4}  => {{\"best_target\": \"{h4}\", \"best_value\": {int(val_h4)}}}")