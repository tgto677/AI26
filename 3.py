class TreeNode:
    def __init__(self, value=None, children=None):
        self.value = value # 叶子节点的得分
        self.children = children if children is not None else []

# 叶子节点
leaf1 = TreeNode(value=3)
leaf2 = TreeNode(value=5)
leaf3 = TreeNode(value=6)
leaf4 = TreeNode(value=9)
leaf5 = TreeNode(value=1)
leaf6 = TreeNode(value=2)
# 中间层 (MAX)
max1 = TreeNode(children=[leaf1, leaf2])
max2 = TreeNode(children=[leaf3, leaf4])
max3 = TreeNode(children=[leaf5, leaf6])
# 中间层 (MIN)
min1 = TreeNode(children=[max1, max2])
min2 = TreeNode(children=[max2, max3])
# 根节点 (MAX)
root = TreeNode(children=[min1, min2])

INF = float('inf')


def minimax(root: TreeNode, alpha, beta, ismax=True):
    if root.children == []:
        return root.value
    if ismax:
        max_eval = -INF
        for child in root.children:
            eval = minimax(child, alpha, beta, False)
            max_eval = max(max_eval, eval)
            alpha = max(eval, alpha)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = INF
        for child in root.children:
            eval = minimax(child, alpha, beta, True)
            min_eval = min(min_eval, eval)
            beta = min(eval, beta)
            if beta <= alpha:
                break
        return min_eval
    

print(minimax(root, -INF, INF))
