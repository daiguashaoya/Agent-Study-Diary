"""Day 29 固定模拟卷的三道参考解。请在限时练习结束后核对。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


def length_of_longest_substring(s: str) -> int:
    """第 3 题。窗口左右端点都包含在内。"""
    last: dict[str, int] = {}
    left = best = 0
    for right, char in enumerate(s):
        left = max(left, last.get(char, -1) + 1)
        last[char] = right
        best = max(best, right - left + 1)
    return best


@dataclass
class TreeNode:
    val: int
    left: TreeNode | None = None
    right: TreeNode | None = None


def level_order(root: TreeNode | None) -> list[list[int]]:
    """第 102 题。每层开始时记录队长，只消费本层的节点。"""
    if root is None:
        return []
    queue = deque([root])
    levels = []
    while queue:
        layer = []
        width = len(queue)
        for _ in range(width):
            node = queue.popleft()
            layer.append(node.val)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        levels.append(layer)
    return levels


def search(nums: list[int], target: int) -> int:
    """第 33 题。输入由严格递增数组旋转得到，不含重复值。"""
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = (left + right) // 2
        if nums[mid] == target:
            return mid
        if nums[left] <= nums[mid]:
            if nums[left] <= target < nums[mid]:
                right = mid - 1
            else:
                left = mid + 1
        else:
            if nums[mid] < target <= nums[right]:
                left = mid + 1
            else:
                right = mid - 1
    return -1


def main() -> None:
    for s, expected in [("", 0), ("bbbbb", 1), ("abba", 2), ("abcabcbb", 3), ("pwwkew", 3)]:
        assert length_of_longest_substring(s) == expected, s

    root = TreeNode(3, TreeNode(9), TreeNode(20, TreeNode(15), TreeNode(7)))
    assert level_order(root) == [[3], [9, 20], [15, 7]]
    assert level_order(None) == []
    assert level_order(TreeNode(1)) == [[1]]
    assert level_order(TreeNode(2, right=TreeNode(4))) == [[2], [4]]

    rotated = [4, 5, 6, 7, 0, 1, 2]
    assert search(rotated, 0) == 4 and search(rotated, 3) == -1
    assert search([], 0) == -1 and search([5], 5) == 0
    assert search([3, 1], 1) == 1 and search([1, 2, 3], 3) == 2
    print("第 3、102、33 题的样例和边界检查均通过。")


if __name__ == "__main__":
    main()
