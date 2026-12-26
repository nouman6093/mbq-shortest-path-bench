# mbq-shortest-path-bench

C++20 concurrency benchmark comparing a coarse-grained **MutexPQ**, a **MultiQueue** ($d=2$ random-choice heaps), and a **MultiBucketQueue** (cache-padded range buckets inspired by SPAA '24 *Multi Bucket Queues*) on parallel Single-Source Shortest Path (skewed power-law-like graph: `N=250,000`, `E~4,000,000`).

## Build & Run (MSYS2 UCRT64 / GCC 15.2.0)

```cmd
set PATH=C:\msys64\ucrt64\bin;%PATH%
g++ -O3 -std=c++20 -march=native -pthread main.cpp -o bench.exe
bench.exe