#include <iostream>
#include "Functions.h"
#include <chrono>

int main()
{
	Dataset* dataset = new Dataset[0];
	int n = 150;
	ReadData(dataset, n);

	srand(unsigned(time(NULL)));
	randperm(dataset, n);

	int Nd = 150;
	int INPUT_DIM = 4;
	int OUT_DIM = 3;
	int H_DIM = 10;

	double** W1 = new double* [INPUT_DIM];
	double* b1 = new double[H_DIM];
	for (int i = 0; i < INPUT_DIM; i++)
		W1[i] = new double[H_DIM];

	double** W2 = new double* [H_DIM];
	double* b2 = new double[OUT_DIM];
	for (int i = 0; i < H_DIM; i++)
		W2[i] = new double[OUT_DIM];

	int a = 0, b = 1;
	for (int i = 0; i < H_DIM; i++) {
		b1[i] = (double(rand()) * (b - a) / RAND_MAX + a);
		for(int j = 0; j < INPUT_DIM; j++)
			W1[j][i] = (double(rand()) * (b - a) / RAND_MAX + a);
	}

	for (int i = 0; i < OUT_DIM; i++) {
		b2[i] = (double(rand()) * (b - a) / RAND_MAX + a);
		for (int j = 0; j < H_DIM; j++)
			W2[j][i] = (double(rand()) * (b - a) / RAND_MAX + a);
	}

	//#######################

	double* t1 = new double[H_DIM];
	double* h1 = new double[H_DIM];

	double* t2 = new double[OUT_DIM];
	double* z = new double[OUT_DIM];

	double* y_full = new double[OUT_DIM];

	double* dE_t2 = new double[OUT_DIM];

	double** dE_W2 = new double* [H_DIM];
	for (int i = 0; i < H_DIM; i++) {
		dE_W2[i] = new double[OUT_DIM];
	}

	double* dE_b2 = new double[OUT_DIM];
	double* dE_t1 = new double[H_DIM];
	double* dE_h1 = new double[H_DIM];

	double** dE_W1 = new double* [INPUT_DIM];
	for (int i = 0; i < INPUT_DIM; i++) {
		dE_W1[i] = new double[H_DIM];
	}

	double* dE_b1 = new double[H_DIM];

	//#######################

	float ALPHA = 0.0002;
	int NUM_EPOCHS = 400;

	double E;

	for (int ep = 0; ep < NUM_EPOCHS; ep++) {
		for (int m = 0; m < Nd; m++) {
			
			//Прямой проход #######################

			for (int j = 0; j < H_DIM; j++) {
				t1[j] = 0.;
				for (int i = 0; i < INPUT_DIM; i++)
					t1[j] += dataset[m].X[i] * W1[i][j];
				t1[j] += b1[j];

				h1[j] = ReLu(t1[j]);
				
			}

			double s = 0;
			for (int j = 0; j < OUT_DIM; j++) {
				
				t2[j] = 0.;
				for (int i = 0; i < H_DIM; i++)
					t2[j] += h1[i] * W2[i][j];
				t2[j] += b2[j];

				s += exp(t2[j]);
			}	
			
			for (int j = 0; j < OUT_DIM; j++) {
				z[j] = exp(t2[j]) / s;
			}

			int iy = dataset[m].y;
			E = CE(z, iy);

			//Обратный проход #######################

			for (int j = 0; j < OUT_DIM; j++)
				y_full[j] = 0;
			y_full[iy] = 1;

			for (int j = 0; j < H_DIM; j++) {
				dE_t2[j] = z[j] - y_full[j];

				for (int i = 0; i < H_DIM; i++)
					dE_W2[i][j] = h1[i] * dE_t2[j];

				dE_b2[j] = dE_t2[j];
			}

			for (int i = 0; i < H_DIM; i++) {
				dE_h1[i] = 0;
				for (int j = 0; j < OUT_DIM; j++)
					dE_h1[i] += dE_t2[j] * W2[i][j];

				dE_t1[i] = dE_h1[i] * ReLu_Deriv(t1[i]);
			}

			for (int j = 0; j < H_DIM; j++) {
				for (int i = 0; i < INPUT_DIM; i++)
					dE_W1[i][j] = dataset[m].X[i] * dE_t1[j];

				dE_b1[j] = dE_t1[j];
			}

			for (int j = 0; j < H_DIM; j++) {
				for (int i = 0; i < INPUT_DIM; i++)
					W1[i][j] -= ALPHA * dE_W1[i][j];

				dE_b1[j] -= ALPHA * dE_b1[j];
			}

			for (int j = 0; j < OUT_DIM; j++) {
				for (int i = 0; i < H_DIM; i++)
					W2[i][j] -= ALPHA * dE_W2[i][j];

				dE_b2[j] -= ALPHA * dE_b2[j];
			}
		}
	}

	int correct = 0;
	for (int m = 0; m < Nd; m++) {
		for (int j = 0; j < H_DIM; j++) {
			t1[j] = 0.;
			for (int i = 0; i < INPUT_DIM; i++)
				t1[j] += dataset[m].X[i] * W1[i][j];
			t1[j] += b1[j];
			h1[j] = ReLu(t1[j]);
		}

		double s = 0;
		for (int j = 0; j < OUT_DIM; j++) {
			t2[j] = 0.;
			for (int i = 0; i < H_DIM; i++)
				t2[j] += h1[i] * W2[i][j];
			t2[j] += b2[j];
			s += exp(t2[j]);
		}

		int jmax = -1;
		double zmax = -1.;
		for (int j = 0; j < OUT_DIM; j++) {
			z[j] = exp(t2[j]) / s;

			if (zmax < z[j]) {
				jmax = j;
				zmax = z[j];
			}
		}

		int iy = dataset[m].y;

		if (iy == jmax) correct++;
	}

	cout << "Correct = " << correct << ", Percent = " << float(correct) / float(Nd) << endl;

	return 0;
}