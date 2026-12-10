
# DAY 9: DICTIONARY FREQUENCY COUNT + MAJORITY ELEMENT

# Dictionary frequency counting
numbers = [1, 2, 2, 3, 2, 4, 1]

frequency = {}

for num in numbers:
    frequency[num] = frequency.get(num, 0) + 1

print("Frequency:", frequency)


# LeetCode 169: Majority Element
def majority_element(nums):
    frequency = {}

    for num in nums:
        frequency[num] = frequency.get(num, 0) + 1

        if frequency[num] > len(nums) // 2:
            return num


print("Majority:", majority_element([3, 2, 3]))
print("Majority:", majority_element([2, 2, 1, 1, 1, 2, 2]))
