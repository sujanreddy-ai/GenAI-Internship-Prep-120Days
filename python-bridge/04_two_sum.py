
# DAY 4: PYTHON DICTIONARIES + TWO SUM

# Dictionary basics
student = {
    "name": "Sujan",
    "age": 20,
    "branch": "CSE"
}

print("Student:", student)
print("Name:", student["name"])

student["age"] = 21
print("Updated age:", student["age"])


# LeetCode 1: Two Sum
def two_sum(nums, target):
    seen = {}

    for i, num in enumerate(nums):
        complement = target - num

        if complement in seen:
            return [seen[complement], i]

        seen[num] = i

    return []


print(two_sum([2, 7, 11, 15], 9))
print(two_sum([3, 2, 4], 6))
print(two_sum([3, 3], 6))
