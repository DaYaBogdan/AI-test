#pragma once

#include <iostream>
#include <string>
#include <fstream>
#include <cmath>
#include <algorithm>

using namespace std;

struct Dataset 
{
	double X[4];
	int y;
};

void ReadData(Dataset* (&d), int n);

void randperm(Dataset* matrix, int size);

double ReLu(double t);

double CE(double* z, int y);

double ReLu_Deriv(double t);