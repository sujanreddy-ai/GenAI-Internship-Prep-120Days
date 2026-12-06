
# DAY 5: PYTHON STRINGS + REMOVE DUPLICATES

# Python String basics
text = "GenAI Engineering"

print("Original:", text)
print("First character:", text[0])
print("Length:", len(text))
print("Uppercase:", text.upper())
print("Lowercase:", text.lower())

# Strings are immutable
# text[0] = "g"  # This would cause an error


# LeetCode 26: Remove Duplicates from Sorted Array
def remove_duplicates(nums):
    if not nums:
        return 0

    k = 1

    for i in range(1, len(nums)):
        if nums[i] != nums[k - 1]:
            nums[k] = nums[i]
            k += 1

    return k


numbers = [1, 1, 2, 2, 3]
k = remove_duplicates(numbers)

print("Unique count:", k)
print("Unique elements:", numbers[:k])

