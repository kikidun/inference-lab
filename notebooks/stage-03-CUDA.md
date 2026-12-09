What is CUDA?
Compute Unified Device Architecture, introduced by NVIDIA in 2006, enabled any computational workload to use the throughput capability of GPUs independent of graphics APIs. 

The CPU and the memory connected to it are called the host and host memory. 

The GPU and the memory directly connected to it are referred to as the device and device memory. 

Execution always starts on the CPU. The host code, which runs on the CPU, can use CUDA APIs to copy data between the host memory and device memory, start code executing on the GPU, and wait for data copies or GPU code to complete. 

The code an application executes on the GPU is called device code, and a function that is invoked for execution on the GPU is called a kernel for historical reasons. (I wonder if that's because, back in the day for GPUs, the kernel would be written for each game to run the GPU for a game-specific reason? The GPU is kind of its own computer because it has memory and a processor of its own, so the kernel is probably just an abstraction on how to run that? )

What is a CUDA Kernel?
A kernel is a function that is invoked for execution on the GPU. 
What is a CUDA Graph?
A graph is a series of operations, such as kernel launches and data movement, that are connected by dependencies. instead of dispatching a SIMT or TILE kernel (which, if I understood correctly, steps through the same code across many threads in parallel with masked branching or parallel branching) Allows the graph to be defined once and launched repeatedly, so the setup is done in advance. The GPU can efficiently perform a workflow many times without needing to do any of the steps required to instantiate the workflow. 


What even is a GPU? 

in CUDA land A GPU is a collection of Streaming Multiprocessors (SMs) which are organized into groups called Graphics Processing Clusters (GPCs).

Each SM contains:
- a local register file
- a unified data cache
- a number of functional units that perform computations. 

The unified data cache provides the physical resources for shared memory and L1 cache. The allocation of the unified data cache to L1 and shared memory can be configured at runtime. (This seems cool because it means that you can either choose to have more cache or spend less time copying data.)The sizes of different types of memory and the number of functional units within an SM can vary across GPU architectures. 

(Not going to go into the Programming model but I am unironically reading about Warp Lanes. I will have to come back to this eventually because it's possible that understanding the warp execution model will help me understand global memory coalescing and shared memory bank access patterns (if those end up being important to me in the future))

GPU Memory 
TLDR; GPU DRAM is global memory because it is accessible to all SMs in the GPU. The DRAM attached to the CPU is called system memory or host memory. 

GPUs, like CPUs, use virtual memory addressing. You can control the locality of data when desired. 

