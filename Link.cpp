#include "Link.h"
#include "Neuron.h"

bool operator!=(const Neuron& a, const Neuron& b) {
	return &a != &b;
}
Link::Link(Neuron& from, Neuron& to):
	_source(from),
	_target(to)
{
#ifdef _DEBUG
	// search for duplicates
	for (Link* link : from._linksOut) {
		assert(&link->_target != &to);
	}
	for (Link* link : to._linksIn) {
		assert(&link->_source != &from);
	}
#endif
	_source._linksOut.push_back(this);
	_target._linksIn.push_back(this);
}
Link::~Link() {
	bool removed = _source._linksOut.removeOne(this);
	assert(removed);
	
	removed = _target._linksIn.removeOne(this);
	assert(removed);
}
void Link::setActivate() {
	b = _target.thr;
}