#pragma once

#define divUp(x, m)   (((x) + (m)-1) / (m))
#define alignUp(x, c) (divUp((x), (c)) * (c))
