import tensorflow as tf
import numpy as np

# Step 1: Create sample input
x = tf.constant([
    [
        [1.0, 0.0, 1.0, 0.0, 0.5, 0.2, 0.3, 0.7],
        [0.0, 2.0, 0.0, 2.0, 0.1, 0.4, 0.6, 0.8],
        [1.0, 1.0, 1.0, 1.0, 0.9, 0.3, 0.2, 0.5],
        [0.5, 0.5, 0.5, 0.5, 0.7, 0.1, 0.4, 0.6],
        [0.2, 0.8, 0.3, 0.9, 0.6, 0.2, 0.5, 0.1]
    ]
])

# Step 2: Define Multi-Head Attention
attention_layer = tf.keras.layers.MultiHeadAttention(
    num_heads=2,
    key_dim=4
)

# Step 3: Perform self-attention
output, attention_scores = attention_layer(
    query=x,
    key=x,
    value=x,
    return_attention_scores=True
)

# Step 4: Display input shape
print("Input Shape:")
print(x.shape)

# Step 5: Display attention output
print("\nAttention Output Shape:")
print(output.shape)

print("\nAttention Output:")
print(output.numpy())

# Step 6: Display attention scores
print("\nAttention Scores Shape:")
print(attention_scores.shape)

print("\nAttention Scores:")
print(attention_scores.numpy())