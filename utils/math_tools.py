def is_perfect_square_binary(n: int) -> bool:
    """
    Check if a number is a perfect square using binary search.

    Args:
        n (int): The number to check.

    Returns:
        bool: True if the number is a perfect square, False otherwise.
    """
    if n < 0:
        return False
    if n == 0 or n == 1:
        return True

    left, right = 1, n // 2
    while left <= right:
        mid = (left + right) // 2
        square = mid * mid
        if square == n:
            return True
        elif square < n:
            left = mid + 1
        else:
            right = mid - 1
    return False