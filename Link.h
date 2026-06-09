#pragma once
#include "Vector.h"

class Link;
class Neuron; // NeuroCluster
using bioId = uint32_t; // cluster id

// link containers, input/output of the cluster
struct LinksI: public Vector<Link*> {};
struct LinksO: public Vector<Link*> {};

class Link {
public:
	Neuron& _source;
	Neuron& _target;
	float b = 1; // bias
	float back = 0; // this signal is sent backwards from activated cluster to source
	
	Link(Neuron& from, Neuron& to);
	~Link();
	void setActivate();
};

struct LinkInitializer { bioId from; bioId to; float b; float back; };