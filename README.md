House Rent Estimator (Because its skyrocketing gurgaon)

A simple machine learning project that predicts **monthly house rent in Gurgaon** using **multivariable linear regression**, implemented completely **from scratch** .

This project was built while learning supervised machine learning concepts from Andrew Ng’s lectures, with a focus on **gradient descent, learning rate, and feature scaling**.


It Estimates the monthly rent of a house based on:
- Area (in sqft)
- Distance from CBD (in km)
- Number of bedrooms (BHK)

Because “why is my rent so high?” deserved a mathematical answer.

## ML Concepts Used
- Multivariable Linear Regression  
- Cost Function (Mean Squared Error)  
- Gradient Descent  
- Learning Rate  
- Feature Scaling (Mean Normalization)

## Dataset
Custom Gurgaon-inspired dataset containing:
- `area_sqft`
- `distance_cbd_km`
- `bhk`
- `rent`

Without feature scaling:
- Gradient descent converges very slowly
- Learning rate must be extremely small

With feature scaling:
- Convergence is much faster
- Larger learning rates work smoothly

Same algorithm. Same data. Very different behavior.

 Clone the repository
```bash
git clone https://github.com/rhyummy/house-rent-estimator.git
cd house-rent
