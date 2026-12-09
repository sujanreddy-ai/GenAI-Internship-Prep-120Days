
# DAY 8: LIST COMPREHENSIONS + MERGE SORTED ARRAY

# List comprehension
numbers = [1, 2, 3, 4, 5]

squares = [num ** 2 for num in numbers]
even_numbers = [num for num in numbers if num % 2 == 0]

print("Squares:", squares)
print("Even numbers:", even_numbers)

# LeetCode 88: Merge Sorted Array
def merge(nums1, m, nums2, n):
    i = m - 1
    j = n - 1
    k = m + n - 1

    while i >= 0 and j >= 0:
        if nums1[i] > nums2[j]:
            nums1[k] = nums1[i]
            i -= 1
        else:
            nums1[k] = nums2[j]
            j -= 1

        k -= 1

    while j >= 0:
        nums1[k] = nums2[j]
        j -= 1
        k -= 1

arr1 = [1, 2, 3, 0, 0, 0]
arr2 = [2, 5, 6]

merge(arr1, 3, arr2, 3)

print("Merged array:", arr1)