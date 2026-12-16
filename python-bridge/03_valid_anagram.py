class Solution:
    def isAnagram(self, s: str, t: str) -> bool:
        if len(s) != len(t):
            return False

        frequency = {}

        for char in s:
            frequency[char] = frequency.get(char, 0) + 1

        for char in t:
            if char not in frequency:
                return False

            frequency[char] -= 1

            if frequency[char] < 0:
                return False

        return True


# Test cases
solution = Solution()

print(solution.isAnagram("anagram", "nagaram"))  # True
print(solution.isAnagram("rat", "car"))          # False
print(solution.isAnagram("a", "a"))              # True
print(solution.isAnagram("ab", "a"))              # False
print(solution.isAnagram("listen", "silent"))     # True