from transformers import pipeline

# Load a sentiment analysis model
classifier = pipeline("sentiment-analysis")

# Example text
text = "I love learning AI! It's amazing."

# Run inference
result = classifier(text)

print(result)
