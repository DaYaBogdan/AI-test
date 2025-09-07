#include "Functions.h"

//using namespace std;

void ReadData(Dataset* (&d), int n)
{
	string filename = "input.csv";
	ifstream reading(filename);

	d = new Dataset[n];
	if (reading) {
		for (int i = 0; i < n; i++) {
			reading >> d[i].y;

			for (int j = 0; j < 4; j++)
				reading >> d[i].X[j];
		}
	}
	else
		cout << "Cannot open file " << filename << endl;

	reading.close();
}

void randperm(Dataset* matrix, int size)
{
	random_shuffle(matrix, matrix + size);
}

double ReLu(double t)
{
	return max(0., t);
}

double CE(double* z, int y)
{
	return -log(z[y]);
}

double ReLu_Deriv(double t)
{
	return t >= 0;
}
