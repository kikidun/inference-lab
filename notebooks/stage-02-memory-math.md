I didn't know that the two bytes that a weight or parameter is made up of were a float value. 

I also didn't know that it's a half-precision 32-bit float. 

Bfloat16 has 8 exponent bits but only 8 precision bits, versus the 24 precision bits of the 32-bit float. 

I would usually look at the size of a model and just try and guess at how much memory it needed, but learning that you can roughly double the number of parameters to get the amount of memory needed to hold the weights is nice. 

To calculate how much memory you need to store one token for a given large language model you calculate:

2 * 2 * num_layers * num_heads * head_size

In order there are:
1. The array of keys and the array of values 
2. The size of each parameter/number
3. Every layer of the model needs a copy
4. You need to know the size of the arrays, which is also known as the d_model number. This is num_heads times head_size. Also called hidden_size in Hugging Face. 

So, for a model with a 8 attention heads, 1,024 head size, and 64 layers:

2 * 2 * 64 * 8 * 1024 = 2,097,152 bytes per token = ~ 2MB!

