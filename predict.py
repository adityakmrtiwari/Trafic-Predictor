import sys
import joblib
import numpy as np
import traceback

def flush_print(*args, **kwargs):
	print(*args, **kwargs)
	sys.stdout.flush()

def main():
	try:
		# Load scalers and model
		x_scaler = joblib.load('model/x_scaler.pkl')
		y_scaler = joblib.load('model/y_scaler.pkl')
		model = joblib.load('model/traffic_model.pkl')

		# Parse command line arguments into a numpy array
		args = sys.argv[1:]
		if not args:
			flush_print("Error: No input provided.")
			sys.exit(1)
		try:
			input_data = np.array([float(arg) for arg in args]).reshape(1, -1)
		except ValueError:
			flush_print("Error: All inputs must be numeric.")
			sys.exit(1)

		# Check input shape matches model expectation
		if input_data.shape[1] != x_scaler.n_features_in_:
			flush_print(f"Error: Expected {x_scaler.n_features_in_} features, got {input_data.shape[1]}.")
			sys.exit(1)

		# Scale the input data
		input_scaled = x_scaler.transform(input_data)
		# Predict
		pred_scaled = model.predict(input_scaled).reshape(-1, 1)
		# Inverse scale
		pred_actual = y_scaler.inverse_transform(pred_scaled)
		# Output only the prediction value
		flush_print(f"{pred_actual[0][0]}")
	except Exception as e:
		flush_print("Error during prediction:", str(e))
		traceback.print_exc()
		sys.exit(1)

if __name__ == "__main__":
	main()
