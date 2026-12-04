# DAY 3: TUPLES + VALID ANAGRAM

# Python Tuple basics
student = ("Sujan", 20, "CSE")

print("Student:", student)
print("Name:", student[0])
print("Length:", len(student))

# LeetCode 242: Valid Anagram

def is_anagram(s, t):
    return sorted(s) == sorted(t)


print(is_anagram("anagram", "nagaram"))
print(is_anagram("rat", "car"))