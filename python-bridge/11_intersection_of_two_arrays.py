
# DAY 11: ARRAYS / HASHING
# LeetCode 349: Intersection of Two Arrays

def intersection(nums1, nums2):
    set1 = set(nums1)
    set2 = set(nums2)

    result = set1 & set2

    return list(result)


print(intersection([1, 2, 2, 1], [2, 2]))
print(intersection([4, 9, 5], [9, 4, 9, 8, 4]))
