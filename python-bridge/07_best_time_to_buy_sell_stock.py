
# DAY 7: FUNCTIONS + BEST TIME TO BUY AND SELL STOCK

# Python function basics
def calculate_profit(buy_price, sell_price):
    return sell_price - buy_price

print("Profit:", calculate_profit(100, 150))


# LeetCode 121: Best Time to Buy and Sell Stock
def max_profit(prices):
    min_price = float("inf")
    max_profit = 0

    for price in prices:
        if price < min_price:
            min_price = price

        profit = price - min_price

        if profit > max_profit:
            max_profit = profit

    return max_profit


print(max_profit([7, 1, 5, 3, 6, 4]))
print(max_profit([7, 6, 4, 3, 1]))

