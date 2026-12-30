export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
.PHONY: run check plots
run: dense.so
	python3 bmfa.py
	python3 check.py
	python3 plot.py
dense.so: dense.cpp
	g++ -O3 -march=native -ffast-math -fopenmp -fPIC -shared $< -o $@
check: dense.so
	python3 check.py
plots:
	python3 plot.py
