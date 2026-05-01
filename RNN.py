import numpy as np

def tanh(x):
    return np.tanh(x)

class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.hidden_size = hidden_size
        
        self.Wxh = np.random.randn(hidden_size, input_size) * 0.01
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.Why = np.random.randn(output_size, hidden_size) * 0.01
        
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))

    def forward(self, inputs):
        h = np.zeros((self.hidden_size, 1))  
        
        for x in inputs:
            x = np.reshape(x, (len(x), 1))
            h = tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)
        
        y = np.dot(self.Why, h) + self.by
        return y, h

inputs = [
    np.array([1, 0]),
    np.array([0, 1]),
    np.array([1, 1])
]

rnn = SimpleRNN(input_size=2, hidden_size=4, output_size=1)

output, hidden = rnn.forward(inputs)

print("Final Output:\n", output)
print("\nFinal Hidden State:\n", hidden)