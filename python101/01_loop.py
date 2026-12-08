#This is a basic for loop
#sep = separator between arguments
#end = what prints after arguments ends

for i in range(7):
    print(i , i+1 , sep=" <3 " , end=" and " )


print() #empty line

for i in range(5):
    for j in range(i):
        print(i-j,end="-")
    print() 

    


#Try pattern printing yourself too, its fun
# https://youtube.com/shorts/Yk-N69BdoI8?si=Ek-L_QNcy_0X3PUw
# https://youtu.be/JzOtBOF5dWc?si=X2wnOgJn94qnwejk