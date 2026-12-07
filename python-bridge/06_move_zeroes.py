
# DAY 6: LOOPS + MOVE ZEROES

# Python loop basics
numbers = [1, 2, 3, 4, 5]

for num in numbers:
    print(num)

# LeetCode 283: Move Zeroes
def move_zeroes(nums):
    position = 0

    for i in range(len(nums)):
        if nums[i] != 0:
            nums[position], nums[i] = nums[i], nums[position]
            position += 1


arr = [0, 1, 0, 3, 12]
move_zeroes(arr)

print("After moving zeroes:", arr)

arr2 = [0, 0, 1]
move_zeroes(arr2)

print("After moving zeroes:", arr2)
