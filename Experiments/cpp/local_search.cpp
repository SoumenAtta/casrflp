// Exact-integer first-improvement insertion/swap descent with random restarts.
// Prefix-membership formulas evaluate a move in O(|i-j|); rebuilding is O(n^2).
// Every returned layout is independently checked by the Python physical evaluator.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using I = __int128_t;
using Clock = std::chrono::steady_clock;
using Vec = std::vector<int>;

I integer(const std::string& s) {
    I x = 0;
    if (s.empty()) throw std::runtime_error("Empty integer");
    for (char c : s) {
        if (c < '0' || c > '9' || x > (((I)1 << 125)-9)/10)
            throw std::runtime_error("Invalid or excessive integer");
        x = x*10+c-'0';
    }
    return x;
}
std::string decimal(I x) {
    if (!x) return "0";
    std::string s;
    while (x) { s += char('0'+x%10); x /= 10; }
    std::reverse(s.begin(),s.end());
    return s;
}
struct Cost {
    I c1=0,c2=0,score=0;
    bool operator<(const Cost& o) const {
        return std::tie(score,c1,c2)<std::tie(o.score,o.c1,o.c2);
    }
};
struct Move { int kind,i,j; }; // 0 swap, 1 remove i then insert at final position j

struct Search {
    int n;
    I a,b;
    std::vector<int64_t> length,degree,cut;
    std::vector<std::vector<int64_t>> weight,prefix;
    std::vector<I> accumulated1,accumulated2;
    Vec p;
    Cost cost;
    Search(int n_,I a_,I b_):n(n_),a(a_),b(b_),length(n),degree(n),cut(n+1),
        weight(n,std::vector<int64_t>(n)),prefix(n+1,std::vector<int64_t>(n)),
        accumulated1(n+1),accumulated2(n+1),p(n) {}
    void rebuild() {
        std::fill(prefix[0].begin(),prefix[0].end(),0);
        cut[0]=0; accumulated1[0]=accumulated2[0]=0;
        for(int t=0;t<n;++t) {
            int v=p[t];
            cut[t+1]=cut[t]+degree[v]-2*prefix[t][v];
            if(cut[t+1]<0) throw std::runtime_error("Negative prefix cut");
            accumulated1[t+1]=accumulated1[t]+(I)length[v]*(cut[t]+cut[t+1]);
            accumulated2[t+1]=accumulated2[t]+(I)length[v]*((I)cut[t]*cut[t]+(I)cut[t+1]*cut[t+1]);
            for(int u=0;u<n;++u) prefix[t+1][u]=prefix[t][u]+weight[v][u];
        }
        if(cut[n]) throw std::runtime_error("Final cut is nonzero");
        cost={accumulated1[n],accumulated2[n],a*accumulated1[n]+b*accumulated2[n]};
    }
    Cost candidate(Move m) const {
        int lo=std::min(m.i,m.j),hi=std::max(m.i,m.j);
        int moved=p[m.i],left=p[lo],right=p[hi];
        I c1=cost.c1-(accumulated1[hi+1]-accumulated1[lo]);
        I c2=cost.c2-(accumulated2[hi+1]-accumulated2[lo]);
        int64_t previous=cut[lo];
        for(int t=lo;t<=hi;++t) {
            int v;
            int64_t next;
            if(m.kind==0) {
                v=t==lo?right:(t==hi?left:p[t]);
                next=t==hi?cut[t+1]:cut[t+1]+degree[right]-degree[left]
                    +2*(prefix[t+1][left]-prefix[t+1][right]+weight[left][right]);
            } else if(m.i<m.j) {
                v=t==hi?moved:p[t+1];
                next=t==hi?cut[t+1]:cut[t+2]-degree[moved]+2*prefix[t+2][moved];
            } else {
                v=t==lo?moved:p[t-1];
                next=t==hi?cut[t+1]:cut[t]+degree[moved]-2*prefix[t][moved];
            }
            c1+=(I)length[v]*(previous+next);
            c2+=(I)length[v]*((I)previous*previous+(I)next*next);
            previous=next;
        }
        return {c1,c2,a*c1+b*c2};
    }
    void apply(Move m) {
        if(m.kind==0) std::swap(p[m.i],p[m.j]);
        else { int v=p[m.i]; p.erase(p.begin()+m.i); p.insert(p.begin()+m.j,v); }
        rebuild();
    }
};

int main(int argc,char** argv) {
    try {
        int n,restarts; std::string astr,bstr; uint64_t seed,limit; double seconds;
        if(!(std::cin>>n>>astr>>bstr>>seed>>limit>>seconds>>restarts) || n<2 || n>2000 ||
           !limit || seconds<=0 || restarts<1) throw std::runtime_error("Invalid search header");
        I a=integer(astr),b=integer(bstr);
        if(!a&&!b) throw std::runtime_error("Zero objective");
        Search s(n,a,b);
        I L=0,W=0;
        for(auto& l:s.length) {
            if(!(std::cin>>l)||l<=0||l>=((int64_t)1<<62)) throw std::runtime_error("Invalid length");
            L+=l;
        }
        for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
            auto& w=s.weight[i][j];
            if(!(std::cin>>w)||w<0||w>=((int64_t)1<<60)) throw std::runtime_error("Invalid weight");
            W+=w;
        }
        W/=2;
        if(W>=((I)1<<60) || L>=((I)1<<62)) throw std::runtime_error("Excessive integer sums");
        I cap=((I)1<<125);
        // Multiplications are checked by division before they are evaluated.
        I c1cap=2*L*W;
        if(W && c1cap>=cap/W) throw std::runtime_error("Excessive quadratic score");
        I c2cap=c1cap*W;
        if((a && c1cap>=cap/a)||(b && c2cap>=cap/b)||a*c1cap+b*c2cap>=cap)
            throw std::runtime_error("Excessive objective score");
        for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
            if(s.weight[i][j]!=s.weight[j][i]||(i==j&&s.weight[i][j]))
                throw std::runtime_error("Invalid flow matrix");
            s.degree[i]+=s.weight[i][j];
        }
        Vec seen(n);
        for(int& v:s.p) {
            if(!(std::cin>>v)||v<0||v>=n||seen[v]++) throw std::runtime_error("Invalid permutation");
        }
        auto start=Clock::now();
        auto elapsed=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
        s.rebuild();
        if(argc>1 && std::string(argv[1])=="--probe") {
            int count; std::cin>>count;
            std::cout<<"{\"moves\":[";
            for(int k=0;k<count;++k) {
                Move m; std::cin>>m.kind>>m.i>>m.j;
                if(m.kind<0||m.kind>1||m.i<0||m.i>=n||m.j<0||m.j>=n||m.i==m.j)
                    throw std::runtime_error("Invalid move");
                Cost c=s.candidate(m);
                if(k) std::cout<<',';
                std::cout<<"[\""<<decimal(c.c1)<<"\",\""<<decimal(c.c2)<<"\"]";
            }
            std::cout<<"]}\n"; return 0;
        }
        Vec best=s.p; Cost bestcost=s.cost;
        std::mt19937_64 rng(seed);
        std::vector<Move> moves;
        for(int i=0;i<n;++i) for(int j=0;j<n;++j) if(i!=j) {
            moves.push_back({1,i,j});
            if(i<j) moves.push_back({0,i,j});
        }
        uint64_t evaluated=0,accepted=0; int starts=0,local_optima=0;
        bool stop=false;
        for(int r=0;r<restarts&&!stop;++r) {
            ++starts;
            if(r) { std::shuffle(s.p.begin(),s.p.end(),rng); s.rebuild(); }
            if(s.cost<bestcost) { best=s.p; bestcost=s.cost; }
            for(;;) {
                std::shuffle(moves.begin(),moves.end(),rng);
                bool improved=false;
                for(Move m:moves) {
                    if(evaluated>=limit||elapsed()>=seconds) { stop=true; break; }
                    Cost c=s.candidate(m); ++evaluated;
                    if(c<s.cost) {
                        s.apply(m); ++accepted;
                        if(s.cost.c1!=c.c1||s.cost.c2!=c.c2) throw std::runtime_error("Move delta mismatch");
                        if(s.cost<bestcost) { best=s.p; bestcost=s.cost; }
                        improved=true; break;
                    }
                }
                if(stop) break;
                if(!improved) { ++local_optima; break; }
            }
        }
        std::string reason=evaluated>=limit?"evaluation_limit":(elapsed()>=seconds?"time_limit":"restart_limit");
        std::cout<<"{\"permutation\":[";
        for(int i=0;i<n;++i) { if(i)std::cout<<','; std::cout<<best[i]; }
        std::cout<<"],\"raw1\":\""<<decimal(bestcost.c1)<<"\",\"raw2\":\""<<decimal(bestcost.c2)
                 <<"\",\"evaluations\":"<<evaluated<<",\"accepted_moves\":"<<accepted
                 <<",\"starts\":"<<starts<<",\"local_optima\":"<<local_optima
                 <<",\"search_seconds\":"<<elapsed()<<",\"termination\":\""<<reason<<"\"}\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 2; }
}
