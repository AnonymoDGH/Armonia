CXX = g++
CXXFLAGS = -std=c++17 -O2 -march=native -I. -I../eigen
LDFLAGS = -static
TARGET = armonia_train.exe

SRCS = train.cpp
OBJS = $(SRCS:.cpp=.o)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

train.o: train.cpp core/tensor.h core/layers.h core/attention.h training/trainer.h

run: $(TARGET)
	./$(TARGET)

clean:
	del /Q $(OBJS) $(TARGET) 2>nul
