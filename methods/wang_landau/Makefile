export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
.PHONY: sample plots compare all
all: sample
	$(MAKE) compare
sample: low tail dos
	./low > low.txt
	./tail > tail.txt
	./dos
low tail dos: %: %.cpp
	g++ -O3 -fopenmp $< -o $@
plots:
	python3 estimate.py
	python3 bound.py
	python3 check.py
	python3 temp.py
	python3 critical.py
compare: plots
	python3 replay.py
	python3 overlay.py
