from flask import Flask, request, render_template,redirect
import pandas as pd
import os
import pickle
from catboost import CatBoostRegressor

data = pd.read_csv('data/dataset.csv')
dat = pd.read_csv("swiggy_all_menus_india.csv")
model = CatBoostRegressor()
model.load_model("dish_rating_model.cbm")

def get_recommendations(Category, top_n=10):
    feature_cols = ['State', 'City', 'Restaurant Name', 'Category',
                'Location', 'Dish Name', 'Price (INR)']
    X = Category[feature_cols]
    preds = model.predict(X)
    results = list(zip(Category['Dish Name'], preds))
    preds_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    return preds_sorted[:top_n]

app =Flask(__name__)

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/order', methods=['GET', 'POST'])
def order():
    if request.method == 'POST':
        # Get form data
        state = request.form.get('state')
        city = request.form.get('city')
        restaurant = request.form.get('restaurant')
        location = request.form.get('location')
        category = request.form.get('category')
        dish = request.form.get('dish')
        price = request.form.get('price')

        # Save to Excel
        order_data = pd.DataFrame([{
            'State': state,
            'City': city,
            'Restaurant Name': restaurant,
            'Location': location,
            'Category': category,
            'Dish Name': dish,
            'Price': price
        }])

        if os.path.exists('orders.xlsx'):
            existing = pd.read_excel('orders.xlsx')
            final = pd.concat([existing, order_data], ignore_index=True)
        else:
            final = order_data

        final.to_excel('orders.xlsx', index=False)
        return redirect('/order')

    user_features = {}  # you can fill with user info if needed
    recommendations = get_recommendations(dat, top_n=10)

    states = sorted(data['State'].dropna().astype(str).unique())
    cities = sorted(data['City'].dropna().astype(str).unique())
    restaurants = sorted(data['Restaurant Name'].dropna().astype(str).unique())
    locations = sorted(data['Location'].dropna().astype(str).unique())
    categories = sorted(data['Category'].dropna().astype(str).unique())
    dishes = sorted(data['Dish Name'].dropna().astype(str).unique())


    return render_template('order.html',
                           states=states, cities=cities, restaurants=restaurants,
                           locations=locations, categories=categories, dishes=dishes,
                           data=data.to_dict(orient='records'))




if __name__ == '__main__':
    app.run(debug=True)
