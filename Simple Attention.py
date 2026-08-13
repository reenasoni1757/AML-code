import tensorflow as tf

# Step 1: Create input embeddings
X = tf.constant([
    [1.0, 0.0, 1.0, 0.0],
    [0.0, 2.0, 0.0, 2.0],
    [1.0, 1.0, 1.0, 1.0]
])

# Step 2: Define weight matrices for Query, Key and Value
W_Q = tf.constant([
    [0.1, 0.2, 0.3, 0.4],
    [0.5, 0.6, 0.7, 0.8],
    [0.9, 1.0, 1.1, 1.2],
    [1.3, 1.4, 1.5, 1.6]
])

W_K = tf.constant([
    [0.2, 0.3, 0.4, 0.5],
    [0.6, 0.7, 0.8, 0.9],
    [1.0, 1.1, 1.2, 1.3],
    [1.4, 1.5, 1.6, 1.7]
])

W_V = tf.constant([
    [0.3, 0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9, 1.0],
    [1.1, 1.2, 1.3, 1.4],
    [1.5, 1.6, 1.7, 1.8]
])

# Step 3: Calculate Query, Key and Value
Q = tf.matmul(X, W_Q)
K = tf.matmul(X, W_K)
V = tf.matmul(X, W_V)

# Step 4: Calculate attention scores
scores = tf.matmul(Q, K, transpose_b=True)

# Step 5: Scale the attention scores
d_k = tf.cast(tf.shape(K)[-1], tf.float32)
scaled_scores = scores / tf.sqrt(d_k)

# Step 6: Apply Softmax
attention_weights = tf.nn.softmax(scaled_scores, axis=-1)

# Step 7: Calculate final attention output
output = tf.matmul(attention_weights, V)

# Display results
print("Query (Q):")
print(Q.numpy())

print("\nKey (K):")
print(K.numpy())

print("\nValue (V):")
print(V.numpy())

print("\nAttention Scores:")
print(scores.numpy())

print("\nScaled Attention Scores:")
print(scaled_scores.numpy())

print("\nAttention Weights:")
print(attention_weights.numpy())

print("\nFinal Attention Output:")
print(output.numpy())