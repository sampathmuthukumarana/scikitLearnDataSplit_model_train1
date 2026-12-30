import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

data = {
    "size":[
        1000, 1500, 2000, 2500,3000,
        3500, 4000, 4500, 5000, 5500],
    "bedrooms":[
        2,3,4,5,4,
        3,4,5,4,5
    ],
    "year":[
        10,8,6,5,4,
        3,2,2,3,1
    ],
    "price":[
        100000,150000,200000,250000,300000,
        350000,400000,450000,500000,550000
    ]
}

df = pd.DataFrame(data)

features_x = df[["size", "bedrooms", "year"]]

target_y = df[["price"]]

# print(features_x.head())
# print(target_y.head())

# print(df)
# print(df.head())

X_train, X_test, y_train, y_test = train_test_split(
    features_x,
    target_y,
    test_size=0.2,
    random_state=42,
)

# print("x_train",X_train)
# print("y_train",y_train)
# print("x_test",X_test)
# print("y_test",y_test)

model = LinearRegression()
model.fit(X_train, y_train)

prediction = model.predict(X_test)

# print(prediction)

new_house = pd.DataFrame(
    [[1450,5,2]],
    columns=["size", "bedrooms", "year"]
)

new_house_price = model.predict(new_house)

print(new_house_price)