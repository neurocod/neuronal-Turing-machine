#include "Neuron.h"
#include "SemanticNN.h"
#include <iostream>

Neuron::Neuron(Neuron::Type type, bioId id, SemanticNN& brain):
	_type(type), _id(id), _brain(brain)
{
}
Neuron::~Neuron() {
	_linksIn.deleteAllByStart();
	_linksOut.deleteAllByStart();
	_brain.removeNeuron(this);
}
void Neuron::send() {
	_sent = true;
	for (Link* link : _linksOut) {
		link->_target += link->b;
	}
}
void Neuron::sendBack() {
	for (const Link* link : _linksIn) {
		link->_source += link->back * link->_source.thr;
	}
}
void Neuron::print() const {
	static const char* const typeNames[Neuron::TypeLast] = {
		"Sensor", "Permanent", "Temp", "Cmd", "Hippo", "Effector"
	};
	const char* typeName = (_type >= 0 && _type < Neuron::TypeLast) ? typeNames[_type] : "?";
	std::cout << "Neuron id=" << _id
		<< "+1 type=" << typeName
		<< " act=" << act
		<< " thr=" << thr
		<< (isActive() ? " (active)" : "")
		<< " linksIn=" << _linksIn.size()
		<< " linksOut=" << _linksOut.size()
		<< " sent=" << _sent
		<< " isSystem=" << _isSystem
		<< " isPermanent=" << _isPermanent
		<< " comment='" << _comment << "'\n";
}
/*Neuron* Neuron::prevNC()const {
	if (lTIn.empty())
		return nullptr;
	Link* link = *lTIn.begin();
	return &link->_from;
}
Neuron* Neuron::lastNextNC()const {
	if (lTOut.empty())
		return nullptr;
	return &lTOut.back()->_to;
}*/